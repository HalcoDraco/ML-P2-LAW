"""The team's documented 75/25 On-policy recipe, using the unchanged lab backbone and DUO loss."""
import ast
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def upstream_nelbo(lab):
    """Load just the released, dependency-free DUO loss, without Lightning imports.

    The exact AST is compiled from the staged read-only source; no formula rewrite.
    Its source hash is recorded with the experiment. No torch.compile startup cost.
    """
    tree = ast.parse((lab / "algo.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "DUO_BASE")
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                    and node.name == "nll_per_token")
    function.decorator_list = []
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(lab / "algo.py"), "exec"), namespace)
    return namespace["nll_per_token"]


def depth_probabilities(k=32):
    tail = torch.arange(3, k + 1, dtype=torch.float64)
    weights = ((tail + 1) / tail).log()
    return torch.cat([torch.tensor([.1, .5], dtype=torch.float64), .4 * weights / weights.sum()])


def draw_plan(step, batch, device, *, seed=433, on_policy_rate=.25):
    """Stateless seeds keep branch, depths, examples and priors paired across arms."""
    cpu = torch.Generator().manual_seed(seed + step * 1009)
    on_policy = bool(torch.rand((), generator=cpu) < on_policy_rate)
    passes = (int(torch.multinomial(depth_probabilities(), 1, generator=cpu)) + 1
              if on_policy else (1 if torch.rand((), generator=cpu) < .1 else 2))
    transition = int(torch.randint(max(1, passes - 1), (), generator=cpu))
    generator = torch.Generator(device=device).manual_seed(seed + step * 1009 + 1)
    # Antithetic t across the *effective* batch, then sliced into microbatches.
    t = .001 + .999 * (torch.arange(batch, device=device)
                       + torch.rand(batch, device=device, generator=generator)) / batch
    draws = torch.rand(3, batch, device=device, generator=generator)
    temperature = torch.where(draws[2] < .5, 1 / 3 + 2 / 3 * draws[0], 1 + 2 * draws[1])
    return dict(on_policy=on_policy, passes=passes, transition=transition,
                t=t, temperature=temperature[:, None, None])


class Objective:
    def __init__(self, net, lab):
        from models.dit_loop import LAWTrajectory
        self.net, self.trajectory_type = net, LAWTrajectory
        self.nelbo = upstream_nelbo(lab)
        self.vocab = net.vocab_embed.matrix.shape[0]

    def __call__(self, x0, lengths, plan, *, injected=False, seed=0):
        b, length = x0.shape
        positions = torch.arange(length, device=x0.device)[None]
        valid = positions >= lengths[:, :1]
        # EOS/padding are supervised as in the released TinyGSM fine-tuning script,
        # but only actual program content is eligible for carry corruption.
        content = valid & (positions < lengths[:, 1:] - 1)
        generator = torch.Generator(device=x0.device).manual_seed(seed)
        injection_rng = torch.Generator(device=x0.device).manual_seed(seed + 99173)
        passes = plan["passes"]
        if plan["on_policy"]:
            grid = plan.get("times", torch.linspace(1, 0, 32, device=x0.device)[:passes])
            times = grid[:, None].expand(-1, b)
            alpha = torch.zeros(b, 1, device=x0.device)
        else:
            offsets = torch.arange(passes, device=x0.device)[:, None] / 512
            low = offsets[-1]
            start = (low + plan["t"] * (1 - low)).clamp_min(torch.nextafter(low, low.new_ones(())))
            times = start[None] - offsets
            alpha = .001 + .999 * (1 - times[0, :, None])
        random_ids = torch.randint(self.vocab, (b, length), device=x0.device, generator=generator)
        if plan["on_policy"]:
            xt = random_ids
        else:
            keep = torch.rand(b, length, device=x0.device, generator=generator) < alpha
            xt = torch.where(keep, x0, random_ids)
        xt = torch.where(valid, xt, x0)
        trajectory = self.trajectory_type(xt, valid, True, None)
        corruption = dict(correct=0, wrong=0, eligible=0)
        for j in range(passes):
            last = j == passes - 1
            sigma = -(.001 + .999 * (1 - times[j])).log()
            # Important: no cached detached bf16 weights from the no-grad warmup.
            with torch.amp.autocast("cuda", enabled=False, cache_enabled=False):
                log_p, trajectory = self.net.forward_law(
                    trajectory, sigma, prediction_grad=last, return_carry=not last,
                    carry_temperature=plan["temperature"], temperature=1.)
            if not last and injected and j == plan["transition"]:
                t = times[j + 1, :, None]  # Recipient time, matching the documented recipe.
                p_wrong, p_correct = .05 + .05 * t, .10 - .05 * t
                uniform = torch.rand(b, length, device=x0.device, generator=injection_rng)
                wrong = content & (uniform < p_wrong)
                correct = content & (uniform >= p_wrong) & (uniform < p_wrong + p_correct)
                alternative = torch.randint(self.vocab - 1, (b, length), device=x0.device,
                                             generator=injection_rng)
                alternative += (alternative >= x0).long()
                replacements = torch.where(wrong, alternative, x0)
                embedding = F.embedding(replacements, self.net.vocab_embed.matrix)
                carry = torch.where((wrong | correct)[..., None], embedding, trajectory.carry)
                trajectory = replace(trajectory, carry=carry)
                corruption = dict(correct=int(correct.sum()), wrong=int(wrong.sum()),
                                  eligible=int(content.sum()))
        if plan["on_policy"]:
            per_token = -log_p.float().gather(-1, x0[..., None]).squeeze(-1)
        else:
            per_token = self.nelbo(SimpleNamespace(vocab_size=self.vocab), log_p.float(),
                                   xt, x0, alpha, -.999 * torch.ones_like(alpha))
        return (per_token * valid).sum(), valid.sum(), corruption
