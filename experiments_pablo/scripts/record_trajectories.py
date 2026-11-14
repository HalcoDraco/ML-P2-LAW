#!/usr/bin/env python
"""Record the per-step trajectory of LAW sampling on GSM8K problems (raw data for the
stopping-time study; RESEARCH_PLAN.md O5, definitions in NOTATION.md).

What it records
  It runs the lab's own LAW sampler (github/law/samplers.py, LAWSampler) on the first N
  GSM8K test problems with the lab's GSM8K evaluation settings and reads the denoiser
  prediction p_hat = softmax(g(h)/T) after every pass s = 1..S, on the generated slots
  only (prompt slots are never stored):
    - during the run, per step and slot: entropy, the top-K tokens with their
      log-probabilities (so top-1 token and top-1 vs top-2 margin), and one sampled
      decode (the lab's raw decoder eta_raw, drawn from a private RNG stream);
    - per step and slot, also: Jensen-Shannon divergence and total variation between
      p_hat at this step and at the previous one;
    - at the end, every per-step decode (sampled and argmax) is detokenized and scored
      with the lab's sandbox, giving a 0/1 correctness per step and decoder.
  All metrics are computed in float64 from the model's bf16 logits. The full p_hat vectors
  are not stored (about 22 GB for 16 problems at 32 steps, NOTATION.md §6).

Faithfulness
  The sampler is not modified. A forward hook on the LM head (backbone.output_layer) reads
  the logits g(h), and the loop below is samplers.run_sampler unrolled. Extra random draws
  use a private torch.Generator, so the global CUDA RNG stream (prior draw and final decode)
  is the one `main.py mode=gsm8k_eval` uses with the same seed and batch size. The final
  responses are therefore identical to a scripts/run_lab_sample.sh run with the same
  NUM_EXAMPLES, STEPS, TEMPERATURE and BATCH_SIZE (checked in RESEARCH_NOTEBOOK.md).

Output (AGENT_DOCUMENTATION.md §5.2 describes every file and array)
  experiments_pablo/raw_data/<lab setting>/<tag>/
    meta.json  problems.jsonl  decodes.jsonl  metrics.npz  topk.npz  run.log
  scripts/build_dashboard.py turns these into the dashboard's data (AGENT_DOCUMENTATION.md §5.3).

Usage (from the repo root; about 1 minute for 16 problems at 32 steps)
  experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \\
      --num-examples 16 --steps 32 --temperature 0.1
"""
import argparse
import datetime
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # experiments_pablo/
REPO = HERE.parent
LAB = REPO / 'github' / 'law'
SCORER = Path(__file__).resolve().with_name('gsm8k_score.py')

# Everything the lab's code writes stays inside experiments_pablo/ (AGENTS.md).
os.environ.setdefault('HF_HOME', str(HERE / '.cache' / 'huggingface'))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')  # as in the lab's sample scripts
os.environ.setdefault('WANDB_MODE', 'offline')
sys.pycache_prefix = str(HERE / '.cache' / 'pycache')
sys.path[:0] = [str(HERE / 'shims'), str(LAB)]  # flash-attn stand-in, then the lab's modules

DEFAULT_SETTING = ('tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-'
                   'last-only-temperature-rng-3-bs-512')


class Tee:
  """Write to the terminal and to run.log."""

  def __init__(self, *streams):
    self.streams = streams

  def write(self, text):
    for stream in self.streams:
      stream.write(text)
      stream.flush()

  def flush(self):
    for stream in self.streams:
      stream.flush()


def parse_args():
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--setting', default=DEFAULT_SETTING,
                 help='lab GSM8K script under github/law/scripts/sample/, without .sh '
                      '(its Hydra overrides and default checkpoint are used)')
  p.add_argument('--ckpt', help='checkpoint path (default: experiments_pablo/checkpoints/'
                                '<the lab script default>)')
  p.add_argument('--num-examples', type=int, default=16, help='first N GSM8K test problems')
  p.add_argument('--steps', type=int, default=32, help='sampling steps = NFE')
  p.add_argument('--temperature', type=float, default=0.1, help='sampling temperature T')
  p.add_argument('--batch-size', type=int, default=4,
                 help='problems per batch (4 fits in 6 GB of VRAM with room to spare)')
  p.add_argument('--seed', type=int, default=1, help='config.seed (the lab default is 1)')
  p.add_argument('--topk', type=int, default=16, help='tokens kept per step and slot')
  p.add_argument('--timeout', type=float, default=5.0, help='sandbox timeout (lab default 5 s)')
  p.add_argument('--workers', type=int, default=8, help='parallel sandbox processes')
  p.add_argument('--tag', help='run folder name (default steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>)')
  p.add_argument('--out-dir', help='output folder (default experiments_pablo/raw_data/<setting>/<tag>)')
  return p.parse_args()


def lab_script_settings(setting):
  """Fixed Hydra overrides and default checkpoint of a lab sampling script."""
  path = LAB / 'scripts' / 'sample' / f'{setting}.sh'
  text = path.read_text()
  match = re.search(r'CKPT_PATH:-\$\{REPO_ROOT\}/checkpoints/([^}]*)\}', text)
  ckpt_rel = match.group(1) if match else None
  overrides = []
  for line in text.splitlines():
    match = re.match(r'\s+([A-Za-z_][\w.]*)=(\S+?)\s*\\?$', line)
    if not match:
      continue
    key, value = match.group(1), match.group(2).strip('"')
    if '$' in value or key.startswith('hydra.'):
      continue  # paths, steps, temperature, nodes, devices: set below
    overrides.append(f'{key}={value}')
  if 'mode=gsm8k_eval' not in overrides or 'algo=law' not in overrides:
    raise SystemExit(f'{path} is not a LAW GSM8K evaluation script')
  return path, ckpt_rel, overrides


def git_head(path):
  try:
    head = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True,
                          text=True, check=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(path), 'status', '--porcelain'], capture_output=True,
                           text=True, check=True).stdout.strip()
    return head + ('+dirty' if dirty else '')
  except (OSError, subprocess.CalledProcessError):
    return None


def score_response(response, ground_truth, timeout):
  """Run gsm8k_score.py on one response in a fresh process with a hard limit."""
  env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
  request = json.dumps({'response': response, 'ground_truth': ground_truth, 'timeout': timeout})
  try:
    proc = subprocess.run([sys.executable, str(SCORER)], input=request, capture_output=True,
                          text=True, timeout=2 * timeout + 30, env=env)
    result = json.loads(proc.stdout)
  except subprocess.TimeoutExpired:
    result = {'correct': False, 'answer': None, 'gold': None, 'status': 'killed',
              'consistent': True}
  except (json.JSONDecodeError, ValueError):
    result = {'correct': False, 'answer': None, 'gold': None, 'status': 'scorer_error',
              'consistent': True}
  return result


def consecutive_js_tv(logp, prev_logp):
  """JS divergence (nats) and TV distance between two steps' p_hat, per slot.

  logp, prev_logp: (slots, |V|) float64 log-probabilities on the GPU.
  """
  import torch
  p, q = logp.exp(), prev_logp.exp()
  log_m = torch.logaddexp(logp, prev_logp) - math.log(2.0)          # log of the mixture m
  js = (0.5 * ((logp - log_m) * p + (prev_logp - log_m) * q).sum(-1)).clamp_(min=0.0)
  tv = 0.5 * (p - q).abs_().sum(-1)
  return js, tv


def main():
  args = parse_args()
  start = datetime.datetime.now()
  lab_script, ckpt_rel, lab_overrides = lab_script_settings(args.setting)
  ckpt = Path(args.ckpt) if args.ckpt else HERE / 'checkpoints' / ckpt_rel
  if not ckpt.is_file():
    raise SystemExit(f'Missing checkpoint {ckpt}; download it with experiments_pablo/scripts/'
                     f'download.sh {ckpt_rel}')
  n_examples, steps, temperature = args.num_examples, args.steps, args.temperature
  tag = args.tag or (f'steps{steps}_T{temperature:g}_n{n_examples}_bs{args.batch_size}_'
                     f'seed{args.seed}_{start:%Y%m%d-%H%M%S}')
  out = Path(args.out_dir) if args.out_dir else HERE / 'raw_data' / args.setting / tag
  out.mkdir(parents=True, exist_ok=False)
  log_file = open(out / 'run.log', 'w')
  sys.stdout = Tee(sys.__stdout__, log_file)
  sys.stderr = Tee(sys.__stderr__, log_file)
  print(f'[record] {start:%Y-%m-%d %H:%M:%S} -> {out}')

  # Same subset files as scripts/run_lab_sample.sh with NUM_EXAMPLES set (shared cache).
  cache_dir = HERE / 'data_cache' / f'gsm8k_first{n_examples}'
  subset_json = cache_dir / 'gsm8k_test.json'
  if not subset_json.exists():
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = json.load(open(LAB / 'data' / 'gsm8k_test.json'))[:n_examples]
    json.dump(records, open(subset_json, 'w'))

  import numpy as np
  import torch
  import lightning as L
  from hydra import compose, initialize_config_dir
  from omegaconf import OmegaConf
  import main as lab_main  # registers the lab's OmegaConf resolvers; provides _pad_prefix_batch
  import algo
  import dataloader
  import samplers
  import sandbox_gsm8k
  from models.dit_loop import apply_temperature

  overrides = lab_overrides + [
    f'eval.checkpoint_path={ckpt}',
    f'data.data_path={subset_json}',
    f'data.cache_dir={cache_dir}',
    f'sampler.steps={steps}',
    f'sampler.temperature_schedule=constant-{temperature:g}',
    f'loader.eval_batch_size={args.batch_size}',
    f'gsm8k.output_dir={out}',
    'trainer.num_nodes=1',
    'trainer.devices=1',
    f'seed={args.seed}',
  ]
  with initialize_config_dir(config_dir=str(LAB / 'configs'), version_base=None):
    config = compose(config_name='config', overrides=overrides)
  if config.sampler.predictor != 'law' or config.sampler.steps_policy != 'full':
    raise SystemExit('expected the LAW sampler with steps_policy=full')
  (out / 'config.yaml').write_text(OmegaConf.to_yaml(config, resolve=False))

  # The order of main.main() then main._gsm8k_eval() and _sample_gsm8k(), so that the
  # global RNG streams match the lab's evaluation.
  if config.allow_tf32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
  if config.cudnn_benchmark:
    torch.backends.cudnn.benchmark = True
  torch.set_grad_enabled(False)
  L.seed_everything(config.seed)
  tokenizer = dataloader.get_tokenizer(config)
  L.seed_everything(config.seed)  # _gsm8k_eval: seed + global_rank (0)
  device = torch.device('cuda')
  model = algo.LAW.load_from_checkpoint(str(ckpt), tokenizer=tokenizer, config=config,
                                        strict=config.eval.strict_loading, map_location='cpu')
  gc.collect()  # CPU loading + gc: see shims/law_local_main.py
  model.to(device)
  if config.eval.disable_ema:
    model.ema = None
  model._eval_mode()  # EMA weights into the backbone, eval mode
  dataset = dataloader.get_dataset(config, tokenizer, mode='valid')

  n = len(dataset)
  ctx = model.num_tokens
  vocab = model.vocab_size
  topk = args.topk
  prompt_len = np.array([len(dataset[i]['input_ids']) for i in range(n)], dtype=np.int32)
  gen_len = ctx - prompt_len
  slots = int(gen_len.max())
  print(f'[record] {n} problems, {steps} steps, T={temperature:g}, batch {args.batch_size}, '
        f'|V|={vocab}, context {ctx}, generated slots {gen_len.min()}..{gen_len.max()}')

  # Arrays indexed (problem, step, slot): slot j is generated position prompt_len + j.
  entropy = np.full((n, steps, slots), np.nan)
  margin = np.full((n, steps, slots), np.nan)
  topk_logp = np.full((n, steps, slots, topk), np.nan, dtype=np.float32)
  topk_id = np.full((n, steps, slots, topk), -1, dtype=np.int32)
  sample_id = np.full((n, steps, slots), -1, dtype=np.int32)
  js_prev = np.full((n, steps, slots), np.nan, dtype=np.float32)
  tv_prev = np.full((n, steps, slots), np.nan, dtype=np.float32)
  t_grid = None
  step_seconds = []
  nfe = []

  captured = []
  hook = model.backbone.output_layer.register_forward_hook(
    lambda module, inputs, output: captured.append(output))
  private_rng = torch.Generator(device=device)
  private_rng.manual_seed(1_000_003 + config.seed)  # intermediate decodes only

  sampling_start = time.perf_counter()
  for b0 in range(0, n, args.batch_size):
    batch = list(range(b0, min(n, b0 + args.batch_size)))
    ids = [torch.tensor(dataset[i]['input_ids']) for i in batch]
    padded, lengths = lab_main._pad_prefix_batch(ids, device)
    prev_logp = [None] * len(batch)                                # log p_hat at step k-1
    # == model.generate_samples(...) == samplers.run_sampler(...), unrolled.
    state = model.sampler.init_state(model, len(batch), num_steps=config.sampler.steps,
                                     eps=1e-5, prefix_tokens=padded, prefix_lengths=lengths)
    if len(state.timesteps) - 1 != steps:
      raise SystemExit('unexpected number of sampling steps')
    t_grid = state.timesteps[:steps].double().cpu().numpy()
    k = 0
    while not state.done:
      captured.clear()
      torch.cuda.synchronize()
      tick = time.perf_counter()
      state = model.sampler.step(model, state)
      torch.cuda.synchronize()
      step_seconds.append(time.perf_counter() - tick)
      if len(captured) != 1:
        raise SystemExit(f'expected one backbone pass per step, saw {len(captured)}')
      logits = captured.pop()                                       # (B, ctx, V) bf16, g(h)
      last = state.done
      if last != (k == steps - 1):
        raise SystemExit('sampler finished at an unexpected step')
      for bi, i in enumerate(batch):
        p0, g = int(prompt_len[i]), int(gen_len[i])
        lg = logits[bi, p0:]                                        # generated slots only
        scaled = apply_temperature(lg, temperature)                 # bf16, as the sampler
        logp = torch.log_softmax(scaled.double(), dim=-1)           # log p_hat, float64
        entropy[i, k, :g] = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
        top_lp, top_id = logp.topk(topk, dim=-1)
        margin[i, k, :g] = (top_lp[:, 0].exp() - top_lp[:, 1].exp()).cpu().numpy()
        topk_logp[i, k, :g] = top_lp.float().cpu().numpy()
        topk_id[i, k, :g] = top_id.int().cpu().numpy()
        if prev_logp[bi] is not None:
          js, tv = consecutive_js_tv(logp, prev_logp[bi])
          js_prev[i, k, :g] = js.cpu().numpy()
          tv_prev[i, k, :g] = tv.cpu().numpy()
        prev_logp[bi] = logp
        if last:
          tokens = state.xt[bi, p0:]                                # the run's own decode
        else:  # eta_raw as in LAWSampler.step: Gumbel-max on bf16 probabilities
          probs = scaled.log_softmax(-1).exp()
          u = torch.rand(probs.shape, generator=private_rng, device=device, dtype=probs.dtype)
          tokens = samplers.sample_categorical(probs, gumbel_noise=1e-10 - (u + 1e-10).log())
        sample_id[i, k, :g] = tokens.int().cpu().numpy()
        del lg, scaled, top_lp, top_id
      del logits
      k += 1
    nfe.append(model.sampler.metadata(state)['nfe'])
    print(f'[record] batch {b0 // args.batch_size + 1}: problems {batch[0]}..{batch[-1]} sampled, '
          f'{np.mean(step_seconds[-steps:]):.2f} s/step')
    del prev_logp, state, padded, lengths
    gc.collect()
    torch.cuda.empty_cache()
  hook.remove()
  gpu_seconds = time.perf_counter() - sampling_start
  peak_gib = torch.cuda.max_memory_allocated() / 2**30
  print(f'[record] GPU stage done in {gpu_seconds:.0f} s, peak {peak_gib:.2f} GiB allocated')

  # Detokenize every per-step decode exactly as main._sample_gsm8k does, then score.
  questions = [dataset[i]['prompt'] for i in range(n)]
  truths = [dataset[i]['response_ground_truth'] for i in range(n)]
  responses = {}
  for i in range(n):
    g = int(gen_len[i])
    for k in range(steps):
      responses[(i, k, 'sample')] = tokenizer.decode(sample_id[i, k, :g].tolist(),
                                                     skip_special_tokens=True)
      responses[(i, k, 'argmax')] = tokenizer.decode(topk_id[i, k, :g, 0].tolist(),
                                                     skip_special_tokens=True)
  unique = sorted({(i, text) for (i, _, _), text in responses.items()})
  print(f'[record] scoring {len(unique)} distinct responses '
        f'({len(responses)} decodes) with the lab sandbox, {args.workers} processes...')
  scoring_start = time.perf_counter()
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    scored = list(pool.map(lambda item: score_response(item[1], truths[item[0]], args.timeout),
                           unique))
  results = dict(zip(unique, scored))
  scoring_seconds = time.perf_counter() - scoring_start
  inconsistent = sum(not r['consistent'] for r in scored)
  print(f'[record] scored in {scoring_seconds:.0f} s; statuses: '
        + ', '.join(f'{s} {c}' for s, c in sorted(
            {s: sum(r["status"] == s for r in scored) for s in {r["status"] for r in scored}}.items()))
        + f'; answer/correct inconsistencies: {inconsistent}')

  correct = {d: np.zeros((n, steps), dtype=np.int8) for d in ('sample', 'argmax')}
  with open(out / 'decodes.jsonl', 'w') as f:
    for i in range(n):
      for k in range(steps):
        for decoder in ('sample', 'argmax'):
          text = responses[(i, k, decoder)]
          r = results[(i, text)]
          correct[decoder][i, k] = int(r['correct'])
          f.write(json.dumps({'problem': i, 'step': k + 1, 'decoder': decoder,
                              'correct': int(r['correct']), 'answer': r['answer'],
                              'status': r['status'], 'response': text}) + '\n')
  with open(out / 'problems.jsonl', 'w') as f:
    for i in range(n):
      final = results[(i, responses[(i, steps - 1, 'sample')])]
      f.write(json.dumps({
        'problem': i, 'gsm8k_test_index': i, 'prompt_len': int(prompt_len[i]),
        'gen_len': int(gen_len[i]), 'gold_answer': sandbox_gsm8k._extract_gold_answer(truths[i]),
        'final_correct': int(final['correct']), 'final_answer': final['answer'],
        'final_response': responses[(i, steps - 1, 'sample')],
        'question': questions[i], 'response_ground_truth': truths[i]}) + '\n')

  gen_mask = np.arange(slots)[None, :] < gen_len[:, None]
  np.savez_compressed(
    out / 'metrics.npz',
    problem=np.arange(n, dtype=np.int32), prompt_len=prompt_len, gen_len=gen_len.astype(np.int32),
    gen_mask=gen_mask, t=t_grid,
    correct_sample=correct['sample'], correct_argmax=correct['argmax'],
    top1_id=topk_id[..., 0], top2_id=topk_id[..., 1],
    top1_logp=topk_logp[..., 0], top2_logp=topk_logp[..., 1],
    margin=margin.astype(np.float32), entropy=entropy.astype(np.float32),
    js_prev=js_prev, tv_prev=tv_prev, sample_id=sample_id)
  np.savez_compressed(out / 'topk.npz', topk_logp=topk_logp, topk_id=topk_id)

  end = datetime.datetime.now()
  acc_sample = correct['sample'].mean(0)
  acc_argmax = correct['argmax'].mean(0)
  meta = {
    'description': 'Per-step LAW sampling trajectories on GSM8K (stopping-time study). '
                   'Definitions: experiments_pablo/NOTATION.md; file layout: '
                   'experiments_pablo/AGENT_DOCUMENTATION.md §5.2.',
    'started': f'{start:%Y-%m-%d %H:%M:%S}', 'finished': f'{end:%Y-%m-%d %H:%M:%S}',
    'duration_s': round((end - start).total_seconds(), 1),
    'gpu_stage_s': round(gpu_seconds, 1), 'scoring_s': round(scoring_seconds, 1),
    'mean_sampler_step_s': round(float(np.mean(step_seconds)), 4),
    'command': ' '.join([sys.executable] + sys.argv),
    'task': 'gsm8k', 'setting': args.setting, 'lab_script': str(lab_script.relative_to(REPO)),
    'checkpoint': str(ckpt.relative_to(HERE)) if ckpt.is_relative_to(HERE) else str(ckpt),
    'checkpoint_bytes': ckpt.stat().st_size,
    'hydra_overrides': overrides,
    'num_problems': n, 'gsm8k_test_indices': list(range(n)),
    'steps': steps, 'temperature': temperature, 'batch_size': args.batch_size,
    'seed': int(config.seed), 'topk': topk, 'context_length': ctx, 'vocab_size': vocab,
    'eos_id': tokenizer.eos_token_id, 'pad_id': tokenizer.pad_token_id,
    'bos_id': tokenizer.bos_token_id,
    'decoder_final': config.sampler.noise_removal, 'ema': not config.eval.disable_ema,
    'nfe_per_batch': nfe, 'peak_gpu_gib': round(peak_gib, 2),
    'sandbox_timeout_s': args.timeout, 'distinct_responses_scored': len(unique),
    'answer_correct_inconsistencies': inconsistent,
    'accuracy_final': float(correct['sample'][:, -1].mean()),
    'accuracy_per_step_sample': [round(float(a), 4) for a in acc_sample],
    'accuracy_per_step_argmax': [round(float(a), 4) for a in acc_argmax],
    'versions': {'python': sys.version.split()[0], 'torch': torch.__version__,
                 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)},
    'git': {'repo': git_head(REPO), 'github/law': git_head(LAB)},
    'conventions': {
      'step': 'array index s = 0..S-1 is pass s+1 of S; in the paper it is the pass at time '
              't_n with n = S - s (input c_{t_n}); t[s] is that time',
      'slot': 'array index j = 0..gen_len-1 is sequence position prompt_len + j; '
              'entries with j >= gen_len are padding (NaN or -1; see gen_mask)',
      'units': 'natural log (nats) for entropy, log-probabilities and JS; TV in [0, 1]',
      'precision': 'metrics computed in float64 from the bf16 logits g(h) after the '
                   "sampler's bf16 division by T; stored as float32",
    },
    'files': {
      'metrics.npz': {
        'problem, prompt_len, gen_len': '(P,) problem index, prompt length, generated slots',
        'gen_mask': '(P, J) True where slot j is generated (j < gen_len)',
        't': '(S,) diffusion time of each pass (1 -> 1/S)',
        'correct_sample': '(P, S) 1 if the eta_raw decode of p_hat at step s is correct; '
                          'the last step is the run\'s own decode',
        'correct_argmax': '(P, S) 1 if the argmax (eta_max) decode at step s is correct',
        'top1_id, top2_id': '(P, S, J) most and second most likely token',
        'top1_logp, top2_logp': '(P, S, J) their log-probabilities',
        'margin': '(P, S, J) p_hat(top1) - p_hat(top2)',
        'entropy': '(P, S, J) Shannon entropy of p_hat, nats',
        'js_prev, tv_prev': '(P, S, J) JS divergence (nats) and TV distance between steps s '
                            'and s-1; NaN at s = 0',
        'sample_id': '(P, S, J) tokens of the eta_raw decode at step s',
      },
      'topk.npz': {'topk_logp, topk_id': '(P, S, J, K) top-K log-probabilities and tokens'},
      'decodes.jsonl': 'one line per (problem, step 1..S, decoder): correct, answer, status, '
                       'response text',
      'problems.jsonl': 'one line per problem: question, ground truth, gold answer, prompt '
                        'length, final response, answer and correctness',
    },
  }
  json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
  print(f'[record] final accuracy (eta_raw, last step): {int(correct["sample"][:, -1].sum())}/{n}')
  print('[record] accuracy per step, eta_raw: ' + ' '.join(f'{a:.2f}' for a in acc_sample))
  print('[record] accuracy per step, argmax : ' + ' '.join(f'{a:.2f}' for a in acc_argmax))
  sizes = {p.name: f'{p.stat().st_size / 1e6:.1f} MB' for p in sorted(out.iterdir())}
  print(f'[record] wrote {out}: {sizes}')
  print(f'[record] done in {(end - start).total_seconds():.0f} s')
  print('[record] to view it: experiments_pablo/.venv/bin/python experiments_pablo/scripts/'
        'build_dashboard.py, then open experiments_pablo/dashboard/index.html')


if __name__ == '__main__':
  main()
