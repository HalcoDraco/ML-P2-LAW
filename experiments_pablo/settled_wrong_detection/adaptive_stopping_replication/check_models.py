"""CPU compatibility check before sampling. Run only after the repo's checkpoint audit."""
import json
import hashlib
from tokenizers import Tokenizer
from .setup_study import DATA, MODELS, OLD, queue
from scripts import record_trajectories as recorder
import torch
import yaml
import main  # register the lab's resolvers
import algo
import dataloader
import law_compact
import registry
from hydra import compose, initialize_config_dir
from BAIGES.interpretability import native


def layout(checkpoint):
    state = checkpoint['state_dict']
    return ([(key, tuple(v.shape), str(v.dtype)) for key, v in sorted(state.items())],
            [(tuple(v.shape), str(v.dtype)) for v in checkpoint['ema']['shadow_params']])


def check(task):
    new, old = registry.get(MODELS[task]), registry.get(OLD[task])
    assert new.script == old.script and new.env == old.env and task == new.task
    with new.checkpoint.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    assert digest == new.hf['sha256']
    old_ck = torch.load(old.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    ck = torch.load(new.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert layout(ck) == layout(old_ck)
    training = (yaml.safe_load((new.checkpoint.parent / 'config.yaml').read_text())
                if task == 'gsm8k' else ck['hyper_parameters']['config'])
    previous = old_ck['hyper_parameters']['config']
    assert dict(training['model']) == dict(previous['model'])
    for key in ('name', 'backbone', 'parameterization', 'time_conditioning', 'causal_attention',
                'adaLN', 'diffusion_type', 'dt'):
        assert training['algo'][key] == previous['algo'][key], key
    assert not torch.equal(ck['ema']['shadow_params'][0], old_ck['ema']['shadow_params'][0])
    overrides = recorder.lab_script_overrides(new.script)
    with initialize_config_dir(config_dir=str(recorder.LAB / 'configs'), version_base=None):
        cfg = compose(config_name='config', overrides=overrides + ['trainer.devices=1', 'trainer.num_nodes=1'])
    tok = dataloader.get_tokenizer(cfg)
    if task == 'gsm8k':
        exact = json.loads(Tokenizer.from_file(str(new.checkpoint.parent / 'tokenizer.json')).to_str())
        local = json.loads(tok.backend_tokenizer.to_str())
        for key in ('model', 'normalizer', 'pre_tokenizer', 'decoder', 'added_tokens'):
            assert exact[key] == local[key], key
        model = law_compact.load_compact(algo.LAW, new.checkpoint, config=cfg, tokenizer=tok)
    else:
        model = algo.LAW.load_from_checkpoint(str(new.checkpoint), tokenizer=tok, config=cfg,
                                              strict=True, map_location='cpu')
    model._eval_mode()
    weights = list(model.backbone.parameters())
    assert all(torch.equal(w, ema) and torch.isfinite(w).all()
               for w, ema in zip(weights, ck['ema']['shadow_params'], strict=True))
    if task == 'gsm8k':
        reference = native.Model(ck, type(model.backbone))
        assert all(torch.equal(w, ref) for w, ref in zip(weights, reference.backbone.parameters(), strict=True))
    result = dict(model=new.name, original=old.name, source=new.source(), parameters=len(weights),
                  state_keys=len(ck['state_dict']), architecture=dict(training['model']), sha256=digest)
    print(task, result)
    return result


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / 'compatibility.json').write_text(json.dumps({t: check(t) for t in MODELS}, indent=2))
