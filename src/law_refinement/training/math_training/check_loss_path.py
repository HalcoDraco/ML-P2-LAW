"""Compare loss and gradients with the actual function bodies of the lab's LAW and the team's On-policy rollout on CPU.

Fix noisy inputs, times and temperatures to compare identical realizations. This
tests the differentiable loss/carry path, not Lightning, optimizer or RNG sampling.
"""
import ast
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import warnings

import torch
from omegaconf import OmegaConf

from law_refinement.interpretability import native
from law_refinement.paths import ROOT
from .objective import Objective, draw_plan


def method(path, class_name, name, namespace):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    function.decorator_list = []
    scope = dict(namespace)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def main():
    import math
    torch.set_num_threads(1)
    backbone, _ = native.import_law()
    from models.dit_loop import CarryRegularization
    scope = dict(torch=torch, math=math,
                 models=SimpleNamespace(dit_loop=sys.modules["models.dit_loop"]))
    algorithm, trainer = native.LAB / "algo.py", native.LAB / "trainer_base.py"
    original_nll = method(algorithm, "LAW_BASE", "nll", scope)
    original_schedule = method(algorithm, "LAW_BASE", "_pass_schedule", scope)
    original_loss = method(algorithm, "LAW_BASE", "_pass_loss", scope)
    original_start = method(algorithm, "LAW", "_start_trajectory", scope)
    original_q = method(trainer, "UniformState", "q_xt", scope)
    duo_loss = method(algorithm, "DUO_BASE", "nll_per_token", scope)
    rollout = ROOT / "src/law_refinement/training/rollout.py"  # the On-policy rollout model
    onpolicy_schedule = method(rollout, "PriorRolloutLAW", "_pass_schedule", scope)
    onpolicy_times = method(rollout, "FixedGridPriorRolloutLAW", "_rollout_times", scope)
    config = OmegaConf.create(dict(
        model=OmegaConf.load(native.LAB / "configs/model/small-loop.yaml"),
        algo=OmegaConf.load(native.LAB / "configs/algo/law.yaml")))
    config.model.update(hidden_size=32, cond_dim=32, n_blocks=1, n_heads=4, length=16, dropout=0.)
    config.algo.update(pass_objective="last_only", rollout_grid_size=32, rollout_grid_type="linear")
    torch.manual_seed(433)
    net = backbone(config, 31).train()
    # A nonzero head is needed to test gradients into earlier blocks/carry.
    with torch.no_grad():
        for parameter in net.parameters():
            if torch.count_nonzero(parameter) == 0:
                parameter.normal_(std=.03)
    objective = Objective(net, native.LAB)
    x0 = torch.randint(31, (4, 16))
    lengths = torch.tensor([[4, 13]] * 4)
    valid = torch.arange(16)[None] >= lengths[:, :1]
    results = []
    for on_policy, passes in [(False, 1), (False, 2), (True, 1), (True, 2), (True, 8), (True, 32)]:
        plan = draw_plan(7, 4, "cpu")
        plan.update(on_policy=on_policy, passes=passes)
        config.algo.loss = "ce" if on_policy else "elbo"
        reference = SimpleNamespace(backbone=net, config=config, vocab_size=31, _trainer=None,
                    noise=native.Model.noise, _process_sigma=native.Model._process_sigma,
                    _sigma_from_alphat=native.Model._sigma_from_alphat,
                    _carry_regularization=CarryRegularization(0., 0.))
        reference._sample_pass_count = lambda: passes
        reference._sample_t = lambda *args: plan["t"]
        reference._carry_temperatures = lambda *args: plan["temperature"][None].expand(passes, -1, -1, -1)
        for name, function in [("_pass_loss", original_loss), ("_start_trajectory", original_start),
                               ("nll_per_token", duo_loss), ("_rollout_times", onpolicy_times),
                               ("_pass_schedule", onpolicy_schedule if on_policy else original_schedule)]:
            setattr(reference, name, MethodType(function, reference))
        generator = torch.Generator().manual_seed(99)
        random_ids = torch.randint(31, x0.shape, generator=generator)
        uniform = torch.rand(x0.shape, generator=generator)
        def q_xt(tokens, alpha, use_pure_noise, valid_tokens):
            # Original q uses U<1-alpha; ours uses U<alpha to keep tokens.
            with patch.object(torch, "randint", return_value=random_ids), \
                    patch.object(torch, "rand", return_value=1-uniform):
                return original_q(reference, tokens, alpha, on_policy, valid_tokens)
        reference.q_xt = q_xt
        net.zero_grad(set_to_none=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            own, denominator, _ = objective(x0, lengths, plan, seed=99)
            own = own / denominator
            own.backward()
            gradients = {name: value.grad.clone() for name, value in net.named_parameters()
                         if value.grad is not None}
            net.zero_grad(set_to_none=True)
            per_token, _ = original_nll(reference, x0, x0, None, train_mode=True, valid_tokens=valid)
            expected = per_token.sum() / valid.sum()
            expected.backward()
        delta = max(float((parameter.grad - gradients[name]).abs().max())
                    for name, parameter in net.named_parameters() if name in gradients)
        assert torch.allclose(own, expected, atol=2e-6, rtol=2e-6), (on_policy, passes, own, expected)
        assert delta < 2e-6, (on_policy, passes, delta)
        results.append(dict(on_policy=on_policy, passes=passes, loss=float(own.detach()),
                            reference_loss=float(expected.detach()), max_gradient_difference=delta))
    print(json.dumps(dict(status="passed", dtype="float32", cases=results)), flush=True)


if __name__ == "__main__":
    main()
