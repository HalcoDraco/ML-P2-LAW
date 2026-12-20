#!/usr/bin/env python
"""Record the per-step trajectory of LAW sampling for a model of models.toml
(raw data for the stopping-time study, experiments_pablo/RESEARCH_PLAN.md O5; definitions in NOTATION.md).

What it records
  It runs the lab's own LAW sampler (github/law/samplers.py, LAWSampler) on the first N
  problems of the model's task (or the evaluation-set indices given with --problems), with
  the settings of the model's lab evaluation script, and
  reads the denoiser prediction p_hat = softmax(g(h)/T) after every pass s = 1..S, on the
  generated slots only (the prompt slots hold the clean prompt at every step, so only their
  token ids are stored, as problems.jsonl prompt_tokens):
    - during the run, per step and slot: entropy, the top-K tokens with their
      log-probabilities (so top-1 token and top-1 vs top-2 margin), and one sampled
      decode (the lab's raw decoder eta_raw, drawn from a private RNG stream);
    - per step and slot, also: Jensen-Shannon divergence and total variation between
      p_hat at this step and at the previous one;
    - at the end, every per-step decode (sampled and argmax) is scored the way the lab's
      evaluation scores the final one, giving a 0/1 correctness per step and decoder.
  Step 0 is the input of the first pass, written as weights q_0 over the vocabulary at every
  generated slot: one-hot on the random tokens z (--init tokens), or the --init weights. It is
  recorded like a step (same metrics, decodes and scores; JS and TV of step 1 against it), in
  separate files, step0.npz and decodes_step0.jsonl, so the files of steps 1..S are unchanged.
  All metrics are computed in float64 from the model's bf16 logits. The full p_hat vectors
  are not stored when |V| is large (about 22 GB for 16 GSM8K problems at 32 steps,
  NOTATION.md §6); the top-K arrays hold all of p_hat when K = |V| (Sudoku: 12, Maze: 6).

State update (--state-update; NOTATION.md §3, "Variants of the state update")
  How the soft state moves from one pass to the next. Pass k runs at time t on the input c_t.
    law   (default) the lab's sampler: the next pass gets c_s = p_hat E, the expected
          embedding of the prediction
    flow  a flow-matching Euler step towards it: c_s = (s/t) c_t + (1 - s/t) p_hat E, where
          s is the next pass's time; the state moves only 1/n of the way (n = passes left)
  A variant replaces the carry between two steps of the lab's sampler, which stays
  unmodified (STATE_UPDATES below). At every pass the transformer's actual input is checked
  against the intended state (meta.json "state_check").

Initial state (--init; NOTATION.md §3, "Variants of the initial state")
  The input c_N of the first pass (t = 1), at the generated slots.
    tokens  (default) the lab's prior: random tokens z, uniform over the vocabulary; c_N = E(z)
    gauss   random soft tokens: c_N = softmax(eps / T) E, eps ~ N(0, I) over the vocabulary
            at every slot, T the sampling temperature
  A variant is injected as the first pass's carry (INITS below); z is still drawn, and unused.
  It combines with any --state-update: the flow update starts from this c_N.

Time conditioning (--time; NOTATION.md §3, "Variants of the time conditioning")
  The time t the model is conditioned on at each pass, h = f_theta(c, t), with t = 1 the noise
  end (the first pass) and t -> 0 the clean end. The lab's sampler reads pass k's time from its
  grid, state.timesteps[k].
    lab              (default) the lab's grid, linspace(1, 1e-5, N + 1): t = 1 at the first pass,
                     about 1/N at the last
    const<v>         t = v at every pass, 0 <= v <= 1 (const1: every pass is conditioned like the
                     first one)
    lab<M>-const<v>  passes 1..M on the lab's grid of an M-step run (t = 1 down to about 1/M),
                     then t = v for passes M+1..N (lab180-const0: a full 180-step run, then t = 0,
                     i.e. sigma = 0 under the lab's log-linear noise schedule)
    @file            t_k read from a file, one time per pass k = 0..N-1 (a JSON list, or numbers
                     separated by whitespace or commas), each in [0, 1]: any clock
  A variant replaces the grid after init_state, before the first pass (TIME_SCHEDULES below); the
  sampler is unmodified, still runs N passes and decodes the last one. Only with --state-update
  law, since the flow update reads the grid.

Replicas (--replicas R; since 2026-11-29)
  Each problem R times, in consecutive rows of the same batch: row j of every array is problem
  j // R (evaluation-set index problem_ids[j]), replica j % R. The replicas differ only through the
  global RNG stream (each row draws its own z and decode noise). The batch size must be a multiple
  of R. With R = 1 (the default) the recording is the plain one.

Probes of the training distribution (--probe-train D, --probe-time; since 2026-11-29; scripts/
probes.py, experiments_pablo/config_sweep/PLAN.md §3-4, NOTATION.md §5 "Probes")
  Extra passes of f_theta run between the sampler's passes, on inputs built from the answer x
  (Sudoku and Maze; GSM8K has no token-level answer): D training first passes on x corrupted by the
  lab's uniform forward process at the time of each probed pass, compared with the sampler's outputs
  (probe_train.npz); or fixed inputs (corrupted tokens, training's soft states, the sampler's states
  and their argmax as tokens) given at every time t' of a grid (probe_time.npz). They run with the
  recorder's hooks paused, read the sampler's state without writing it and draw no torch random
  numbers, so every other file is the one of the same run without probes.

Settled and wrong detection (experiments_pablo/settled_wrong_detection/)
  --route-a adds the untempered entropy and Route A's four vectors on the pass grid.
  --sample-hidden with --route-a keeps the block outputs at four passes per run of A.
  --route-b MODELS --repeat-from FIRST repeats that recording, checks its trajectory, and stores
  the pooled features of each frozen per-slot model. See the experiment's AGENTS.md for the queue.
  Part 2 (PLAN_P2.md §5.3; study block version 2): --p2-route-b VERSION=MODELS [...] records Route
  A's nine vectors and the features of each part-2 per-slot bundle, named VERSION in route_b.npz.
  With --repeat-from FIRST it repeats a version-1 first recording and checks its trajectory (mode
  third: only route_a.npz and route_b.npz); without, it is a new recording with every first-recording
  file except the sample of block outputs (mode first_v2), and --p2-part1-route-b MODELS adds part 1's
  features (route_b_part1.npz). The queue is the study's lib/p2_recordings.py.

Tasks
  The task is the lab script's mode=. Everything that differs between tasks is a class below
  (TASKS): which problems, the prompt of a batch, the Hydra overrides, and the scoring.
    gsm8k   (gsm8k_eval)   the GSM8K test problems; the program is detokenized and run in the
                           lab's sandbox (main._sample_gsm8k, sandbox_gsm8k.evaluate_samples)
    sudoku  (sudoku_eval)  the lab's generated validation puzzles (scripts/sudoku_data.py);
                           exact match of the 89 solution tokens (main._sudoku_eval), plus the
                           wrong cells and constraint violations of the grid (NOTATION.md §5,
                           item 7)
    maze    (maze_eval)    the lab's generated validation mazes (scripts/maze_data.py); correct =
                           a valid shortest path with the maze copied exactly, the paper's
                           metric (utils.maze_solution_validity, as main._maze_eval), plus the
                           lab's other three criteria, the cells that differ from the labelled
                           solution and the violations of the grid (NOTATION.md §5, item 8)
  A model with another mode needs a new class here (AGENT_DOCUMENTATION.md §4.7).

Faithfulness
  The sampler is not modified. A forward hook on the LM head (backbone.output_layer) reads
  the logits g(h), a forward pre-hook on the first transformer block reads the input of
  every pass, and the loop below is samplers.run_sampler unrolled. Extra random draws
  use a private torch.Generator, so the global CUDA RNG stream (prior draw and final decode)
  is the one the lab's evaluation uses with the same seed and batch size. With the default
  --state-update law, the final decodes are therefore identical to a scripts/run_lab_sample.sh
  run of the same model with the same NUM_EXAMPLES, STEPS, TEMPERATURE and BATCH_SIZE
  (AGENT_DOCUMENTATION.md §4.6). Another update starts from the same z and uses the same
  final-decode noise; it has no lab counterpart, and the per-pass state check covers it.
  Another --init draws its noise from a second private generator, so z and the final-decode
  noise stay the lab's too, and runs that differ only in --state-update share their c_N.

Output (AGENT_DOCUMENTATION.md §5.2 describes every file and array)
  raw_data/<model>/<tag>/
    meta.json  problems.jsonl  decodes.jsonl  metrics.npz  topk.npz  step0.npz
    decodes_step0.jsonl  config.yaml  run.log
    probe_train.npz (--probe-train)  probe_time.npz (--probe-time)
  scripts/build_dashboard.py turns these into the dashboard's data (AGENT_DOCUMENTATION.md §5.3).

Usage (from the repo root; the models: scripts/registry.py, or --list)
  .venv/bin/python scripts/record_trajectories.py \\
      gsm8k-ft50k --num-examples 16 --steps 32 --temperature 0.1      # about 1.5 min
  .venv/bin/python scripts/record_trajectories.py \\
      sudoku-hard --num-examples 16 --steps 100 --temperature 0.3     # about 16 s
  .venv/bin/python scripts/record_trajectories.py \\
      sudoku-hard --num-examples 16 --steps 100 --temperature 0.3 --state-update flow
  .venv/bin/python scripts/record_trajectories.py \\
      sudoku-hard --num-examples 16 --steps 100 --temperature 0.3 --init gauss
  .venv/bin/python scripts/record_trajectories.py \\
      maze-hard --num-examples 16 --steps 256 --temperature 1
  .venv/bin/python scripts/record_trajectories.py \\
      sudoku-hard --num-examples 8 --replicas 2 --probe-train 2 --steps 64 --temperature 1
  .venv/bin/python scripts/record_trajectories.py \\
      sudoku-hard --problems 0-7,24,39,59,95,123,174,187,197 --steps 128 --temperature 1 --probe-time
"""
import argparse
import dataclasses
import datetime
import gc
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root
LAB = ROOT / 'github' / 'law'
SCORER = Path(__file__).resolve().with_name('gsm8k_score.py')

# Everything the lab's code writes stays in our folders, never in github/law (AGENTS.md).
os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')  # as in the lab's sample scripts
os.environ.setdefault('WANDB_MODE', 'offline')
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')
sys.path[:0] = [str(ROOT / 'shims'), str(LAB)]  # flash-attn stand-in, then the lab's modules
sys.path.append(str(ROOT / 'scripts'))           # registry, sudoku_data, maze_data

import registry  # noqa: E402  (scripts/registry.py: the models of models.toml)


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
  p.add_argument('model', nargs='?', help='model of models.toml (see --list)')
  p.add_argument('--list', action='store_true', help='list the models and exit')
  p.add_argument('--num-examples', type=int, default=16,
                 help='first N problems of the task: GSM8K test problems, Sudoku validation puzzles, '
                      'Maze validation mazes')
  p.add_argument('--problems',
                 help='record these problems instead of the first N, in this order: indices into the '
                      "task's evaluation set (GSM8K test index, Sudoku or Maze validation index), as a "
                      'comma-separated list with ranges (0-99,150) or @file (a JSON list, or indices '
                      'separated by whitespace or commas). Sets N; --num-examples is ignored')
  p.add_argument('--steps', type=int, help="sampling steps = NFE (default: the lab script's, "
                                           '512 for TinyGSM, 180 for Sudoku, 800 for Maze)')
  p.add_argument('--temperature', type=float, default=1.0, help='sampling temperature T (default 1)')
  p.add_argument('--batch-size', type=int,
                 help='problems per batch (default: 4 for GSM8K, which fits 6 GB of VRAM with room '
                      "to spare; the lab script's sudoku.batch_size, 64, for Sudoku, and its "
                      'maze.batch_size, 16, for Maze)')
  p.add_argument('--seed', type=int, default=1, help='config.seed (the lab default is 1)')
  p.add_argument('--state-update', choices=list(STATE_UPDATES), default='law',
                 help="how the soft state moves between passes: 'law' = the lab's sampler, "
                      "c_s = p_hat E (default); 'flow' = a flow-matching Euler step, "
                      'c_s = (s/t) c_t + (1 - s/t) p_hat E (NOTATION.md §3)')
  p.add_argument('--init', choices=list(INITS), default='tokens',
                 help="the first pass's input at the generated slots: 'tokens' = the lab's prior, "
                      "c_N = E(z) with z random tokens (default); 'gauss' = random soft tokens, "
                      'c_N = softmax(eps/T) E with eps ~ N(0, I) over the vocabulary (NOTATION.md §3)')
  p.add_argument('--time', default='lab',
                 help="the time t the model is conditioned on at each pass: 'lab' = the lab's grid, "
                      "1 down to about 1/N (default); 'const<v>' = t = v at every pass (const1); "
                      "'lab<M>-const<v>' = the lab's grid of an M-step run for the first M passes, "
                      "then t = v (lab180-const0); 0 <= v <= 1; '@file' = one time per pass read from a "
                      'file (a JSON list, or numbers separated by whitespace or commas). Only with '
                      '--state-update law (NOTATION.md §3)')
  p.add_argument('--replicas', type=int, default=1,
                 help='record each problem R times, in consecutive rows of the same batch (row j is '
                      'problem j // R, replica j %% R); the batch size must be a multiple of R (default 1)')
  p.add_argument('--probe-train', type=int, default=0, metavar='D',
                 help='E1 of experiments_pablo/config_sweep/PLAN.md: at about 40 passes, D training first '
                      "passes on the answer corrupted at the pass's time, compared with the sampler's "
                      'outputs (probe_train.npz; Sudoku and Maze; scripts/probes.py)')
  p.add_argument('--probe-time', action='store_true',
                 help="E2 of the same plan: fixed inputs given at every time t' of a grid "
                      '(probe_time.npz; Sudoku and Maze, no replicas; scripts/probes.py)')
  routes = p.add_mutually_exclusive_group()
  routes.add_argument('--route-a', action='store_true', help="record Route A's vectors on the pass grid")
  routes.add_argument('--route-b', metavar='MODELS', type=Path,
                      help="apply Route B's per-slot models from MODELS (.npz) while sampling")
  routes.add_argument('--p2-route-b', metavar='VERSION=MODELS', nargs='+',
                      help="settled and wrong detection, part 2: Route A's nine vectors and the features of each "
                           'part-2 per-slot bundle MODELS, stored as VERSION in route_b.npz')
  p.add_argument('--p2-part1-route-b', metavar='MODELS', type=Path,
                 help="with --p2-route-b on a new recording: also apply part 1's per-slot models (route_b_part1.npz)")
  p.add_argument('--sample-hidden', action='store_true',
                 help='with --route-a, keep the generated slots of each block at four passes per run of A')
  p.add_argument('--repeat-from', metavar='FIRST', type=Path,
                 help='with --route-b or --p2-route-b, the first recording to repeat and match exactly')
  p.add_argument('--topk', type=int, default=16,
                 help='tokens kept per step and slot (at most |V|: 12 for Sudoku, 6 for Maze)')
  p.add_argument('--metrics', choices=('loop', 'batched'), default='loop',
                 help="how the per-step metrics are computed: 'loop' = one problem at a time (default; "
                      "every recording before 2026-11-30); 'batched' = the whole batch at once, which "
                      'needs every problem to have the same prompt and generated lengths (Sudoku, Maze). '
                      'Same values and decodes, far fewer kernel launches; for fast GPUs where the '
                      'per-problem loop, not the model, sets the pace (AGENT_DOCUMENTATION.md §10)')
  p.add_argument('--ckpt', help="checkpoint to load instead of the model's (e.g. a local training output)")
  p.add_argument('--timeout', type=float, default=5.0, help='GSM8K: sandbox timeout (lab default 5 s)')
  p.add_argument('--workers', type=int, default=8, help='GSM8K: parallel sandbox processes')
  p.add_argument('--tag', help='run folder name (default steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>)')
  p.add_argument('--out-dir', help='output folder (default raw_data/<model>/<tag>)')
  return p.parse_args()


def parse_problems(spec):
  """--problems: '0-99,150' or '@file' (a JSON list, or indices separated by whitespace or
  commas) -> list of distinct non-negative ints, in the given order."""
  text = Path(spec[1:]).read_text() if spec.startswith('@') else spec
  text = text.strip()
  if text.startswith('['):
    ids = [int(v) for v in json.loads(text)]
  else:
    ids = []
    for part in re.split(r'[\s,]+', text):
      if not part:
        continue
      lo, sep, hi = part.partition('-')
      ids += list(range(int(lo), int(hi) + 1)) if sep else [int(lo)]
  if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
    raise SystemExit(f'--problems: expected distinct non-negative indices, got {spec[:80]!r}')
  return ids


def lab_script_overrides(path):
  """Fixed Hydra overrides of a lab sampling script.

  The `python -u -m main ...` command is joined across its line continuations and split
  like the shell does, so quoted arguments ('algo.pass_count_probabilities=[0.1,0.9]')
  are kept. Arguments that use shell variables (paths, steps, temperature, difficulty,
  nodes, devices) and hydra.* are left out: main() and the task set them.
  """
  text = path.read_text()
  command = re.search(r'^\s*python\s+-u\s+-m\s+main\s+(.*)$', re.sub(r'\\\n', ' ', text), re.M)
  if not command:
    raise SystemExit(f'{path}: no `python -u -m main ...` command')
  overrides = []
  for arg in shlex.split(command.group(1)):
    key, eq, value = arg.partition('=')
    if eq and '$' not in value and not key.startswith('hydra.'):
      overrides.append(arg)
  if 'algo=law' not in overrides:
    raise SystemExit(f'{path} is not a LAW evaluation script (algo=law)')
  return overrides


def lab_default_steps(path):
  match = re.search(r'STEPS="\$\{STEPS:-(\d+)\}"', path.read_text())
  if not match:
    raise SystemExit(f'{path}: no default STEPS; pass --steps')
  return int(match.group(1))


def git_head(path):
  try:
    head = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True,
                          text=True, check=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(path), 'status', '--porcelain'], capture_output=True,
                           text=True, check=True).stdout.strip()
    return head + ('+dirty' if dirty else '')
  except (OSError, subprocess.CalledProcessError):
    return None


def _js_kernel(d):
  """f(d) = (1+d) log(1+d) + (1-d) log(1-d) for d in [-1, 1], accurate down to d -> 0
  (series below |d| = 1e-2, where the closed form cancels to first order)."""
  import torch
  d2 = d * d
  series = d2 * (1 + d2 * (1 / 6 + d2 * (1 / 15 + d2 / 28)))
  closed = torch.special.xlogy(1 + d, 1 + d) + torch.special.xlogy(1 - d, 1 - d)
  return torch.where(d.abs() < 1e-2, series, closed)


def consecutive_js_tv(logp, prev_logp, chunk=128):
  """JS divergence (nats) and TV distance between two steps' p_hat, per slot.

  logp, prev_logp: (slots, |V|) float64 log-probabilities on the GPU.

  Numerically stable form (NOTATION.md §5, "Precision"). p_hat is close to one-hot, and
  once the mass off the top token a falls below ~1e-16, p(a) and q(a) both round to 1.0:
  the naive 0.5 * sum |p - q| then drops the top token's term and is up to 2x too low,
  and the naive JS gets an absolute noise floor of ~1e-17. Here the top token's terms use
  the exact identity p(a) - q(a) = tau_q - tau_p, with tau = sum_{v != a} of the mass,
  and every JS term is written as m_v f(d_v) / 2 with m = (p + q)/2 and
  d = (p - q)/(p + q) = tanh((log p - log q)/2), so it stays accurate when p ~ q.
  """
  import torch
  js_out, tv_out = [], []
  for r0 in range(0, logp.shape[0], chunk):
    lp, lq = logp[r0:r0 + chunk], prev_logp[r0:r0 + chunk]
    a = lp.argmax(-1, keepdim=True)                                  # top token at step s
    p, q = lp.exp(), lq.exp()
    p.scatter_(-1, a, 0.0)
    q.scatter_(-1, a, 0.0)
    tau_p, tau_q = p.sum(-1), q.sum(-1)                              # mass off token a
    diff = q - p
    top_diff = diff.sum(-1)                         # = tau_q - tau_p = p(a) - q(a), no cancellation
    tv = 0.5 * (diff.abs_().sum(-1) + top_diff.abs())
    del p, q, diff
    m = (torch.logaddexp(lp, lq) - math.log(2.0)).exp_()             # (p + q) / 2
    d = torch.tanh(0.5 * (lp - lq))                                  # (p - q) / (p + q)
    m.scatter_(-1, a, (1.0 - 0.5 * (tau_p + tau_q)).unsqueeze(-1))
    d.scatter_(-1, a, (top_diff / (2.0 - tau_p - tau_q)).unsqueeze(-1))
    d.clamp_(-1.0, 1.0)                    # rounding can push |d| past 1 when the top token switches
    js = 0.5 * (m * _js_kernel(d)).sum(-1)
    js_out.append(js)
    tv_out.append(tv)
    del m, d
  return torch.cat(js_out), torch.cat(tv_out)


# ============================================================================== state updates
# How the soft state moves from one pass to the next (NOTATION.md §3, "Variants of the state
# update"). Pass k = 0..S-1 runs at time t = t_k on the input c_t; the lab's sampler then
# builds the carry c0_hat = p_hat E, with the prompt slots reset to their clean embeddings,
# and feeds it to pass k+1 at time s = t_{k+1}. An update other than 'law' replaces that carry
# after every step but the last with fn(c_t, c0_hat, t, s); the prompt slots keep the lab's
# clean embeddings. No update draws random numbers, so with the same seed and batch size each
# one starts from the same z and uses the same final-decode noise as the lab's evaluation.

def flow_update(c_t, c0_hat, t, s):
  """Euler step of a flow-matching sampler with x0-prediction, on the line from the noise
  (t = 1) to the predicted clean embedding (t = 0): c_s = (s/t) c_t + (1 - s/t) c0_hat."""
  r = s / t
  return r * c_t + (1.0 - r) * c0_hat


STATE_UPDATES = {  # name: (fn or None for the lab's carry as it is, formula for meta.json)
  'law': (None, "c_s = c0_hat = p_hat E: the lab's LAW sampler"),
  'flow': (flow_update, 'c_s = (s/t) c_t + (1 - s/t) c0_hat, with c0_hat = p_hat E, c_t the '
                        "input of the pass at time t and s the next pass's time (s/t ~ (n-1)/n): "
                        'a flow-matching Euler step with x0-prediction'),
}


def updated_state(fn, c_t, c0_hat, valid_tokens, t, s):
  """fn(c_t, c0_hat, t, s) on the generated slots (valid_tokens == 1); the prompt slots keep
  c0_hat, where the lab's _project_prefix_embedding has put their clean embeddings."""
  import torch
  c_s = fn(c_t, c0_hat, t, s).to(c0_hat.dtype)
  if valid_tokens is None:
    return c_s
  return torch.where(valid_tokens.bool().unsqueeze(-1), c_s, c0_hat)


# ============================================================================== initial states
# The input c_N of the first pass (t = 1; NOTATION.md §3, "Variants of the initial state"). The
# lab's sampler draws random tokens z (model.prior_sample: uniform over the vocabulary) and the
# first pass reads E(z). A variant gives every generated slot weights q over the vocabulary and
# hands c_N = q E to the first pass as its carry: with replace injection the transformer reads
# the carry instead of E(z) (dit.py _inject_carry). The prompt slots keep their clean
# embeddings. The noise comes from its own private generator: z is still drawn (and unused),
# so the global RNG stream, and with it the final-decode noise, is the one of the lab's
# evaluation, and runs that differ only in --state-update share their c_N.

def gauss_weights(shape, temperature, generator):
  """Random soft tokens: q = softmax(eps / T), eps ~ N(0, I) i.i.d. over the vocabulary.
  Returns q and log q (float64)."""
  import torch
  eps = torch.randn(shape, generator=generator, device=generator.device, dtype=torch.float32)
  x = eps.double() / temperature
  return torch.softmax(x, dim=-1), torch.log_softmax(x, dim=-1)


INITS = {  # name: (weights fn or None for the lab's E(z), formula for meta.json)
  'tokens': (None, "c_N = E(z), z random tokens uniform over the vocabulary: the lab's prior"),
  'gauss': (gauss_weights, 'c_N = softmax(eps / T) E, eps ~ N(0, I) i.i.d. over the |V| tokens '
                           'of every generated slot, T the sampling temperature: random soft tokens'),
}


def initial_state(fn, embed, xt, valid_tokens, temperature, generator):
  """c_N = q E at the generated slots (q = fn(...) per slot, one draw per problem row of
  context x |V|) and E(x) at the prompt slots. Returns c_N in the carry's dtype, its float64
  recomputation for the state check, the entropy and top weight of q at the generated slots,
  and per row log q at the generated slots, (slots, |V|) float64, for step 0."""
  import torch
  e64 = embed.double()
  c_n, c_n64, entropy, top, logq_gen = [], [], [], [], []
  for b in range(xt.shape[0]):
    q, logq = fn((xt.shape[1], embed.shape[0]), temperature, generator)  # (context, |V|), float64
    gen = (torch.ones(xt.shape[1], dtype=torch.bool, device=xt.device) if valid_tokens is None
           else valid_tokens[b].bool())
    clean = embed[xt[b]]
    c_n.append(torch.where(gen[:, None], q.to(embed.dtype) @ embed, clean))  # as _build_carry
    c_n64.append(torch.where(gen[:, None], q @ e64, clean.double()))
    logq_gen.append(logq[gen])
    del logq
    q = q[gen]
    entropy.append(torch.special.entr(q).sum(-1).cpu())
    top.append(q.max(-1).values.cpu())
    del q
  del e64
  return torch.stack(c_n), torch.stack(c_n64), torch.cat(entropy), torch.cat(top), logq_gen


# ============================================================================== time conditioning
# The time t_k the model is conditioned on at pass k (NOTATION.md §3, "Variants of the time
# conditioning"). LAWSampler.step reads t = state.timesteps[step_idx], turns it into the noise
# level sigma of the adaLN conditioning, and stops after len(timesteps) - 1 passes; nothing else
# in the sampler reads the grid. A variant swaps in another grid of the same length, N + 1
# times of which the first N are read, after init_state and before the first pass.

TIME_SCHEDULES = ('lab', 'const<v>', 'lab<M>-const<v>', '@file')  # the forms of --time, for the help


def read_times(path):
  """The times of --time @file: a JSON list, or numbers separated by whitespace or commas."""
  text = Path(path).read_text().strip()
  if text.startswith('['):
    return [float(v) for v in json.loads(text)]
  return [float(v) for v in re.split(r'[\s,]+', text) if v]


def time_tag(spec):
  """The tag suffix of a --time variant: _time-<spec>, or _time-file-<stem> for @file."""
  if spec == 'lab':
    return ''
  return f'_time-file-{Path(spec[1:]).stem}' if spec.startswith('@') else f'_time-{spec}'


def time_schedule(spec, steps):
  """--time `spec` for an N = `steps` run: (passes on the lab's grid M, the constant time v after
  them or None for the lab's grid throughout, formula for meta.json). For @file, v is the tuple
  of the N times read from the file and M is 0."""
  if spec == 'lab':
    return steps, None, ("t_k = linspace(1, 1e-5, N + 1)[k], k = 0..N-1: the lab's grid, t = 1 at "
                         'the first pass and about 1/N at the last')
  if spec.startswith('@'):
    path = Path(spec[1:])
    if not path.is_file():
      raise SystemExit(f'--time {spec}: no file {path}')
    times = read_times(path)
    if len(times) != steps:
      raise SystemExit(f'--time {spec}: {len(times)} times for {steps} steps; give one per pass')
    if not all(0 <= v <= 1 for v in times):
      raise SystemExit(f'--time {spec}: every time must be in [0, 1]')
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    return 0, tuple(times), (f't_k read from {path} (sha1 {digest}), one per pass k = 0..N-1, from '
                             f'{times[0]:g} to {times[-1]:g}')
  m = re.fullmatch(r'(?:lab(\d+)-)?const(\d*\.?\d+)', spec)
  if not m:
    raise SystemExit(f'--time {spec!r}: expected one of {", ".join(TIME_SCHEDULES)} '
                     '(e.g. const1, lab180-const0)')
  n_lab, value = (int(m.group(1)) if m.group(1) else 0), float(m.group(2))
  if not 0 <= value <= 1:   # t = 0: alpha_0 = 1 and sigma = 0 under the log-linear schedule
    raise SystemExit(f'--time {spec}: the constant time must be in [0, 1]')
  if m.group(1) and not 1 <= n_lab < steps:
    raise SystemExit(f'--time {spec}: M = {n_lab} passes on the lab grid must be at least 1 and '
                     f'fewer than the {steps} steps')
  if n_lab == 0:
    return 0, value, f't_k = {value:g} at every pass k = 0..N-1 (constant time conditioning)'
  return n_lab, value, (f"t_k = linspace(1, 1e-5, {n_lab} + 1)[k] for passes k = 0..{n_lab - 1} (the "
                        f'lab grid of a run with N = {n_lab} steps, t = 1 down to about 1/{n_lab}), then '
                        f't_k = {value:g} for passes k = {n_lab}..N-1')


def time_grid(lab_grid, n_lab, value, eps):
  """The N + 1 times LAWSampler.step reads: the lab's grid of an n_lab-step run (the same
  torch.linspace call as LAWSampler.init_state) for the first n_lab passes, then `value`; the
  last entry, never read, stays the lab's eps. Same dtype and device as the lab's grid."""
  import torch
  if value is None:
    return lab_grid
  steps = len(lab_grid) - 1
  if isinstance(value, tuple):   # @file: the N times of the file, then the lab's last entry
    grid = torch.cat([torch.tensor(value, dtype=lab_grid.dtype, device=lab_grid.device), lab_grid[-1:]])
    if grid.shape != lab_grid.shape:
      raise SystemExit(f'time grid of shape {tuple(grid.shape)}, expected {tuple(lab_grid.shape)}')
    return grid
  head = torch.linspace(1, eps, n_lab + 1, device=lab_grid.device)[:n_lab]
  tail = torch.full((steps - n_lab,), value, dtype=lab_grid.dtype, device=lab_grid.device)
  grid = torch.cat([head.to(lab_grid.dtype), tail, lab_grid[-1:]])
  if grid.shape != lab_grid.shape:
    raise SystemExit(f'time grid of shape {tuple(grid.shape)}, expected {tuple(lab_grid.shape)}')
  return grid


def step0_record(logq, topk, generator=None):
  """Step 0 as a step: the metrics and decodes of the weights q_0 = exp(logq) of the first
  pass's input, (slots, |V|) float64 log-weights at the generated slots. Tokens of zero weight
  (all but z when q_0 is one-hot) are not candidates: id -1 and log-weight -inf in the top-K.
  The sampled decode draws y ~ q_0 by Gumbel-max from `generator`; without one (q_0 one-hot)
  it is the only token of nonzero weight, z itself."""
  import torch
  import samplers
  q = logq.exp()
  top_lp, top_id = logq.topk(topk, dim=-1)
  top_id = torch.where(torch.isfinite(top_lp), top_id, torch.full_like(top_id, -1))
  out = {'entropy': torch.special.entr(q).sum(-1),
         'margin': top_lp[:, 0].exp() - top_lp[:, 1].exp(),
         'topk_logp': top_lp, 'topk_id': top_id}
  if generator is None:
    out['sample_id'] = top_id[:, 0]
  else:
    u = torch.rand(q.shape, generator=generator, device=q.device, dtype=q.dtype)
    out['sample_id'] = samplers.sample_categorical(q, gumbel_noise=1e-10 - (u + 1e-10).log())
  return out


# ============================================================================== tasks
DECODERS = ('sample', 'argmax')


class Task:
  """What differs between tasks. A subclass per lab evaluation mode, registered in TASKS.

  prepare()  runs before the model is loaded and returns the task's Hydra overrides;
  view()     the rows of the lab's evaluation dataset to record: the dataset itself, or the
             --problems indices as rows 0, 1, ...;
  select()   picks the first N rows of that;
  prefix()   builds one batch's prompt as the lab's evaluation does (same RNG use);
  score()    scores every per-step decode, writes decodes.jsonl and problems.jsonl, and
             returns the correctness per decoder, extra arrays and extra meta.json fields.
             Rows of dec_tokens are steps first_step, first_step + 1, ...; with first_step = 0
             (step 0 alone) it writes decodes_step0.jsonl and no problems.jsonl.
  answer()   the token-level answer x at the generated slots of a row, for the probes (only the
             tasks that have one).
  Row i of the recording is evaluation-set problem index(i): i, or the i-th --problems index.
  With --replicas R every problem fills R consecutive rows: ids repeats each index R times, and
  base_ids holds the --problems indices once (None for the first N).
  """
  name = None
  scoring = None

  def __init__(self, model, lab_values, args):
    self.model, self.lab_values, self.args = model, lab_values, args
    self.base_ids = parse_problems(args.problems) if getattr(args, 'problems', None) else None
    self.replicas = int(getattr(args, 'replicas', 1) or 1)
    if self.replicas < 1:
      raise SystemExit('--replicas: expected at least 1')
    if self.replicas == 1:
      self.ids = self.base_ids
    else:
      base = self.base_ids if self.base_ids is not None else list(range(args.num_examples))
      self.ids = [i for i in base for _ in range(self.replicas)]

  def answer(self, dataset, i, prompt_len, gen_len):
    raise SystemExit(f'--probe-train / --probe-time: the {self.name} task has no token-level answer '
                     '(GSM8K would need --answers, experiments_pablo/config_sweep/PLAN.md §3.1; not '
                     'implemented)')

  def index(self, i):
    """Evaluation-set index of recorded row i."""
    return i if self.ids is None else self.ids[i]

  def view(self, dataset):
    if self.ids is None:
      return dataset
    if max(self.ids) >= len(dataset):
      raise SystemExit(f'--problems: index {max(self.ids)} is past the {len(dataset)} problems of the '
                       f'{self.name} evaluation set')
    return IndexView(dataset, self.ids)

  def default_batch_size(self):
    raise NotImplementedError

  @staticmethod
  def decodes_path(out, first_step):
    return out / ('decodes.jsonl' if first_step else 'decodes_step0.jsonl')

  @staticmethod
  def problems_file(out, first_step):
    """problems.jsonl, written with steps 1..S; the scoring of step 0 alone writes nowhere."""
    return open(out / 'problems.jsonl' if first_step else os.devnull, 'w')

  files_doc = {}
  conventions = {}


class IndexView:
  """Rows ids[0], ids[1], ... of a dataset as rows 0, 1, ... (the --problems selection)."""

  def __init__(self, dataset, ids):
    self.dataset, self.ids = dataset, list(ids)

  def __len__(self):
    return len(self.ids)

  def __getitem__(self, i):
    return self.dataset[self.ids[i]]


class Gsm8kTask(Task):
  name = 'gsm8k'
  scoring = "the lab's sandbox (sandbox_gsm8k.evaluate_samples) on the detokenized program"

  def default_batch_size(self):
    return 4

  def subset_cache(self, n_examples):
    # Same subset files as scripts/run_lab_sample.sh with NUM_EXAMPLES set (shared cache). A
    # --problems selection gets its own subset file and cache folder, named by its indices: the
    # lab caches the tokenized set by tokenizer only, not by data_path (AGENT_DOCUMENTATION.md §4.7).
    if self.ids is None:
      return ROOT / 'data_cache' / f'gsm8k_first{n_examples}'
    digest = hashlib.sha1(json.dumps(self.ids).encode()).hexdigest()[:12]
    return ROOT / 'data_cache' / f'gsm8k_ids{len(self.ids)}_{digest}'

  def prepare(self, n_examples, steps, temperature, batch_size, out):
    cache_dir = self.subset_cache(n_examples)
    subset_json = cache_dir / 'gsm8k_test.json'
    if not subset_json.exists():
      cache_dir.mkdir(parents=True, exist_ok=True)
      test = json.load(open(LAB / 'data' / 'gsm8k_test.json'))
      if self.ids is not None and max(self.ids) >= len(test):
        raise SystemExit(f'--problems: index {max(self.ids)} is past the {len(test)} GSM8K test problems')
      records = test[:n_examples] if self.ids is None else [test[i] for i in self.ids]
      json.dump(records, open(subset_json, 'w'))
    return [f'data.data_path={subset_json}', f'data.cache_dir={cache_dir}',
            f'sampler.steps={steps}', f'sampler.temperature_schedule=constant-{temperature:g}',
            f'loader.eval_batch_size={batch_size}', f'gsm8k.output_dir={out}']

  def view(self, dataset):
    return dataset  # the subset JSON already holds the selected problems, in order

  def select(self, dataset, n_examples, tokenizer):
    import numpy as np
    n = len(dataset)  # the subset JSON holds exactly the first n_examples, or the --problems
    return n, np.array([len(dataset[i]['input_ids']) for i in range(n)], dtype=np.int32)

  def prefix(self, dataset, batch, device, tokenizer, lab_main):  # as main._sample_gsm8k
    import torch
    ids = [torch.tensor(dataset[i]['input_ids']) for i in batch]
    return lab_main._pad_prefix_batch(ids, device)

  @staticmethod
  def _score_one(response, ground_truth, timeout):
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

  def score(self, out, dataset, tokenizer, config, n, steps, prompt_len, gen_len, dec_tokens,
            first_step=1):
    import numpy as np
    import sandbox_gsm8k
    args = self.args
    # Detokenize every per-step decode exactly as main._sample_gsm8k does, then score.
    questions = [dataset[i]['prompt'] for i in range(n)]
    truths = [dataset[i]['response_ground_truth'] for i in range(n)]
    if self.ids is not None:  # the tokenized subset holds the --problems, in order
      test = json.load(open(LAB / 'data' / 'gsm8k_test.json'))
      if any(test[self.index(i)]['prompt'] != questions[i] for i in range(n)):
        raise SystemExit('--problems: the tokenized GSM8K subset does not hold the given problems')
    responses = {}
    for i in range(n):
      g = int(gen_len[i])
      for k in range(steps):
        for decoder in DECODERS:
          responses[(i, k, decoder)] = tokenizer.decode(dec_tokens[decoder][i, k, :g].tolist(),
                                                        skip_special_tokens=True)
    unique = sorted({(i, text) for (i, _, _), text in responses.items()})
    print(f'[record] scoring {len(unique)} distinct responses '
          f'({len(responses)} decodes) with the lab sandbox, {args.workers} processes...')
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
      scored = list(pool.map(lambda item: self._score_one(item[1], truths[item[0]], args.timeout),
                             unique))
    results = dict(zip(unique, scored))
    inconsistent = sum(not r['consistent'] for r in scored)
    print(f'[record] scored in {time.perf_counter() - start:.0f} s; statuses: '
          + ', '.join(f'{s} {c}' for s, c in sorted(
              {s: sum(r["status"] == s for r in scored) for s in {r["status"] for r in scored}}.items()))
          + f'; answer/correct inconsistencies: {inconsistent}')
    correct = {d: np.zeros((n, steps), dtype=np.int8) for d in DECODERS}
    with open(self.decodes_path(out, first_step), 'w') as f:
      for i in range(n):
        for k in range(steps):
          for decoder in DECODERS:
            text = responses[(i, k, decoder)]
            r = results[(i, text)]
            correct[decoder][i, k] = int(r['correct'])
            f.write(json.dumps({'problem': i, 'step': k + first_step, 'decoder': decoder,
                                'correct': int(r['correct']), 'answer': r['answer'],
                                'status': r['status'], 'response': text}) + '\n')
    with self.problems_file(out, first_step) as f:
      for i in range(n):
        final = results[(i, responses[(i, steps - 1, 'sample')])]
        f.write(json.dumps({
          'problem': i, 'gsm8k_test_index': self.index(i), 'prompt_len': int(prompt_len[i]),
          'gen_len': int(gen_len[i]), 'gold_answer': sandbox_gsm8k._extract_gold_answer(truths[i]),
          'final_correct': int(final['correct']), 'final_answer': final['answer'],
          'final_response': responses[(i, steps - 1, 'sample')],
          'question': questions[i], 'response_ground_truth': truths[i],
          'prompt_tokens': [int(t) for t in dataset[i]['input_ids']]}) + '\n')
    meta = {'gsm8k_test_indices': [self.index(i) for i in range(n)], 'sandbox_timeout_s': args.timeout,
            'distinct_responses_scored': len(unique),
            'answer_correct_inconsistencies': inconsistent}
    return correct, {}, meta


# Sudoku solution layout (dataloader.SudokuTokenizer): 9 rows of 9 cells with a row
# separator between consecutive rows, so slot 10 r + c is cell (r, c) and slot 10 r + 9
# (r < 8) is a separator.
SUDOKU_CELL_SLOTS = [10 * r + c for r in range(9) for c in range(9)]
SUDOKU_SEP_SLOTS = [10 * r + 9 for r in range(8)]


def sudoku_scores(tokens, puzzle, solution, sep_id):
  """Score decoded Sudoku solutions at every step (NOTATION.md §5, item 7).

  tokens: (P, S, 89) decoded solution slots; puzzle, solution: (P, 89), the prompt's puzzle
  and the reference solution, aligned with the same slots. Returns (P, S) arrays:
    correct      all 89 tokens equal the solution (main._sudoku_eval's exact match)
    wrong_cells  cells (of 81) whose decoded token differs from the solution
    violations   what a sampler could check without the solution: over the 27 rows,
                 columns and 3x3 boxes, the sum of (9 - distinct digits 1-9 in the unit);
                 plus the clue cells whose digit differs from the puzzle; plus the
                 separator slots without the separator. It is 0 exactly when the grid is
                 the puzzle's unique solution, i.e. when `correct`.
    malformed    some cell holds a non-digit token or some separator slot another token
  """
  import numpy as np
  P, S = tokens.shape[:2]
  cells = tokens[..., SUDOKU_CELL_SLOTS].reshape(P, S, 9, 9)
  sol = solution[:, SUDOKU_CELL_SLOTS].reshape(P, 1, 9, 9)
  puz = puzzle[:, SUDOKU_CELL_SLOTS].reshape(P, 1, 9, 9)
  correct = (tokens == solution[:, None, :]).all(-1)
  wrong_cells = (cells != sol).sum((-2, -1))
  digit = (cells >= 1) & (cells <= 9)
  onehot = (cells[..., None] == np.arange(1, 10)) & digit[..., None]      # (P, S, row, col, d)
  rows = onehot.any(3).sum(-1)                                            # distinct digits per row
  cols = onehot.any(2).sum(-1)
  boxes = onehot.reshape(P, S, 3, 3, 3, 3, 9).any((3, 5)).sum(-1)         # (P, S, 3, 3)
  unit_missing = (9 - rows).sum(-1) + (9 - cols).sum(-1) + (9 - boxes).sum((-2, -1))
  clue_changed = ((puz != 0) & (cells != puz)).sum((-2, -1))
  wrong_seps = (tokens[..., SUDOKU_SEP_SLOTS] != sep_id).sum(-1)
  violations = unit_missing + clue_changed + wrong_seps
  malformed = ~digit.all((-2, -1)) | (wrong_seps > 0)
  return {'correct': correct, 'wrong_cells': wrong_cells.astype(np.int16),
          'violations': violations.astype(np.int16), 'malformed': malformed}


def sudoku_grid_text(slots):
  """The 81 cells of an 89-token solution as a string: digits, '.' for any other token."""
  return ''.join(str(int(t)) if 1 <= t <= 9 else '.' for t in (slots[j] for j in SUDOKU_CELL_SLOTS))


class SudokuTask(Task):
  name = 'sudoku'
  scoring = 'exact match of the 89 solution tokens with the unique solution (main._sudoku_eval)'
  files_doc = {
    'metrics.npz': {
      'wrong_cells_sample, wrong_cells_argmax': '(P, S) cells (of 81) whose decoded token differs '
                                                'from the solution',
      'violations_sample, violations_argmax': '(P, S) constraint violations of the decoded grid, '
                                              'checkable without the solution: sum over the 27 rows, '
                                              'columns and boxes of (9 - distinct digits), + clue cells '
                                              'changed, + separator slots wrong; 0 iff correct',
    },
    'topk.npz': {'note': 'K = |V| = 12: the whole of p_hat, sorted'},
    'decodes.jsonl': ('one line per (problem, step 1..S, decoder): correct, answer (the 81 '
                      "cells, '.' for a non-digit token), status (ok, or malformed: a cell "
                      'without a digit or a separator slot without the separator), '
                      'wrong_cells, violations, response (tokenizer.decode of the 89 slots, '
                      "as the lab's results.json 'generated')"),
    'problems.jsonl': ('one line per problem: validation index, difficulty, number of clues, '
                       "puzzle and solution (81 cells, '.' blank) and their 89 tokens aligned "
                       'with the slots, prompt_tokens (the prompt as fed: [BOS] puzzle [BOS]), '
                       'final response, correctness, wrong cells, violations'),
  }
  conventions = {'sudoku_slots': ('slot 10 r + c is cell (r, c) for r, c in 0..8; slot 10 r + 9 '
                                  '(r = 0..7) is the row separator (token 10); tokens 1-9 are digits, '
                                  '0 the empty cell, 11 BOS')}

  def __init__(self, model, lab_values, args):
    super().__init__(model, lab_values, args)
    self.difficulty = model.env.get('DIFFICULTY', 'hard')  # the lab scripts default to hard

  def default_batch_size(self):
    return int(self.lab_values.get('sudoku.batch_size', 64))

  def prepare(self, n_examples, steps, temperature, batch_size, out):
    # The full validation set, as the lab's sudoku_eval reads it; the first N are recorded.
    # Generated on first use with every CPU (scripts/sudoku_data.py; ~13 min for hard).
    import sudoku_data
    self.cache_dir = sudoku_data.CACHE
    sudoku_data.full_dataset(self.difficulty)
    return [f'data.difficulty={self.difficulty}', f'data.cache_dir={self.cache_dir}',
            f'sampler.steps={steps}', f'sampler.temperature_schedule=constant-{temperature:g}',
            f'sudoku.batch_size={batch_size}', f'sudoku.output_dir={out}']

  def select(self, dataset, n_examples, tokenizer):
    import numpy as np
    n = min(n_examples, len(dataset))
    return n, np.full(n, tokenizer.prompt_len, dtype=np.int32)

  def prefix(self, dataset, batch, device, tokenizer, lab_main):  # as main._sudoku_eval
    import torch
    full = torch.stack([dataset[i]['input_ids'] for i in batch])
    padded = full[:, :tokenizer.prompt_len].to(device)
    return padded, torch.full((len(batch),), tokenizer.prompt_len, device=device)

  def answer(self, dataset, i, prompt_len, gen_len):  # the unique solution, 89 tokens
    import torch
    return torch.as_tensor(dataset[i]['input_ids'])[prompt_len:prompt_len + gen_len].numpy().astype('int64')

  def score(self, out, dataset, tokenizer, config, n, steps, prompt_len, gen_len, dec_tokens,
            first_step=1):
    import numpy as np
    import torch
    import sudoku_data
    start = time.perf_counter()
    seq = torch.stack([dataset[i]['input_ids'] for i in range(n)]).numpy().astype(np.int64)
    p0 = tokenizer.prompt_len
    puzzle = seq[:, 1:1 + tokenizer.seq_len]                        # [BOS] puzzle [BOS] solution
    solution = seq[:, p0:]
    sep = tokenizer.row_separator_id
    scores = {d: sudoku_scores(dec_tokens[d].astype(np.int64), puzzle, solution, sep) for d in DECODERS}
    correct = {d: np.zeros((n, steps), dtype=np.int8) for d in DECODERS}
    inconsistent = 0
    with open(self.decodes_path(out, first_step), 'w') as f:
      for i in range(n):
        for k in range(steps):
          for decoder in DECODERS:
            sc, toks = scores[decoder], dec_tokens[decoder][i, k]
            correct[decoder][i, k] = int(sc['correct'][i, k])
            inconsistent += int(bool(sc['correct'][i, k]) != (sc['violations'][i, k] == 0))
            f.write(json.dumps({
              'problem': i, 'step': k + first_step, 'decoder': decoder, 'correct': int(sc['correct'][i, k]),
              'answer': sudoku_grid_text(toks), 'status': 'malformed' if sc['malformed'][i, k] else 'ok',
              'wrong_cells': int(sc['wrong_cells'][i, k]), 'violations': int(sc['violations'][i, k]),
              'response': tokenizer.decode(toks)}) + '\n')
    with self.problems_file(out, first_step) as f:
      for i in range(n):
        fin = dec_tokens['sample'][i, -1]
        f.write(json.dumps({
          'problem': i, 'dataset_index': self.index(i), 'split': 'validation', 'difficulty': self.difficulty,
          'prompt_len': int(prompt_len[i]), 'gen_len': int(gen_len[i]),
          'n_clues': int((puzzle[i, SUDOKU_CELL_SLOTS] != 0).sum()),
          'puzzle': ''.join(str(int(t)) if t else '.' for t in puzzle[i, SUDOKU_CELL_SLOTS]),
          'solution': sudoku_grid_text(solution[i]),
          'puzzle_tokens': puzzle[i].tolist(), 'solution_tokens': solution[i].tolist(),
          'prompt_tokens': seq[i, :p0].tolist(),
          'final_correct': int(scores['sample']['correct'][i, -1]),
          'final_wrong_cells': int(scores['sample']['wrong_cells'][i, -1]),
          'final_violations': int(scores['sample']['violations'][i, -1]),
          'final_response': tokenizer.decode(fin),
          'question': tokenizer.decode(puzzle[i]),
          'response_ground_truth': tokenizer.decode(solution[i])}) + '\n')
    arrays = {}
    for d in DECODERS:
      arrays[f'wrong_cells_{d}'] = scores[d]['wrong_cells']
      arrays[f'violations_{d}'] = scores[d]['violations']
    n_malformed = sum(int(scores[d]['malformed'].sum()) for d in DECODERS)
    print(f'[record] scored {n * steps * len(DECODERS)} decodes by exact match in '
          f'{time.perf_counter() - start:.1f} s; malformed grids: {n_malformed}; '
          f'violations/correct inconsistencies: {inconsistent}')
    meta = {
      'difficulty': self.difficulty, 'dataset_indices': [self.index(i) for i in range(n)],
      'dataset': {'name': 'sudoku', 'split': 'validation', 'difficulty': self.difficulty,
                  'num_train': int(config.data.num_train), 'num_valid': int(config.data.num_valid),
                  'data_seed': int(config.data.data_seed),
                  'cache': str((self.cache_dir / sudoku_data.dataset_dir_name(config)).relative_to(ROOT))},
      'row_separator_id': sep, 'empty_cell_id': tokenizer.empty_token_id,
      'malformed_decodes': n_malformed, 'violations_correct_inconsistencies': inconsistent,
    }
    return correct, arrays, meta


# Maze layout (dataloader.MazeTokenizer): the prompt is the unsolved maze and the generated slots
# are the same grid with one shortest path marked, both flattened row by row with no separators,
# so slot side * r + c is cell (r, c). Tokens: 1 wall '#', 2 open '.', 3 start 'S', 4 goal 'G',
# 5 path 'o'; 0 is reserved and never in the data.

def maze_scores(tokens, maze, solution, tokenizer, cache):
  """Score decoded Maze solutions at every step (NOTATION.md §5, item 8).

  tokens: (P, S, side^2) decoded solution slots; maze, solution: (P, side^2), the prompt's
  maze and the labelled solution (one shortest path marked). cache: dict shared between
  decoders, (problem, tokens) -> per-decode results of the lab's checker. Returns (P, S) arrays:
    correct          the lab's valid_solution, the paper's metric: the 'o' cells form a shortest
                     S -> G path on the maze, and every other cell is copied from the maze
                     (utils.maze_solution_validity, as main._maze_eval)
    valid_path       the lab's valid_path: the same without checking the other cells
    exact            the lab's `correct`: all tokens equal the labelled solution
    path_correct     the lab's path_correct: every cell of the labelled path is marked 'o'
    wrong_cells      cells whose token differs from the labelled solution (> 0 for another
                     shortest path)
    violations       what a sampler could check from the maze alone, without the label:
                     structure_errors + |path_cells - (d - 1)| + breaks, with d the BFS
                     distance S -> G on the maze; 0 exactly when `correct`
    structure_errors cells that differ from the maze once 'o' is read as open: walls, start,
                     goal or open cells not copied, 'o' on a wall, a reserved token
    path_cells       cells marked 'o'
    breaks           connected components (4-neighbour) of the 'o' cells with S and G, minus 1
    malformed        some cell holds the reserved token 0
  """
  import numpy as np
  from scipy import ndimage
  import utils
  P, S, J = tokens.shape
  side = tokenizer.grid_size
  path, opn = tokenizer.path_id, tokenizer.open_id
  sol = solution[:, None, :]
  exact = (tokens == sol).all(-1)
  path_correct = ((tokens == sol) | (sol != path)).all(-1)
  wrong_cells = (tokens != sol).sum(-1)
  structure_errors = (np.where(tokens == path, opn, tokens) != maze[:, None, :]).sum(-1)
  path_cells = (tokens == path).sum(-1)
  malformed = (tokens == tokenizer.blank_id).any(-1)
  cross = ndimage.generate_binary_structure(2, 1)
  shortest, breaks = np.zeros(P, np.int64), np.zeros((P, S), np.int64)
  valid_path, correct = np.zeros((P, S), bool), np.zeros((P, S), bool)
  for i in range(P):
    grid = maze[i].reshape(side, side)
    start = tuple(np.argwhere(grid == tokenizer.start_id)[0])
    goal = tuple(np.argwhere(grid == tokenizer.goal_id)[0])
    shortest[i] = utils._maze_bfs(grid != tokenizer.wall_id, start)[goal]  # moves, as the lab's checker
    ends = (maze[i] == tokenizer.start_id) | (maze[i] == tokenizer.goal_id)
    truth = tokenizer.decode(solution[i])
    for s in range(S):
      key = (i, tokens[i, s].tobytes())
      if key not in cache:
        on = ((tokens[i, s] == path) | ends).reshape(side, side)
        vp, vs = utils.maze_solution_validity(tokenizer.decode(tokens[i, s]), truth)
        cache[key] = (ndimage.label(on, structure=cross)[1] - 1, vp, vs)
      breaks[i, s], valid_path[i, s], correct[i, s] = cache[key]
  violations = structure_errors + np.abs(path_cells - (shortest[:, None] - 1)) + breaks
  i16 = lambda a: a.astype(np.int16)
  return {'correct': correct, 'valid_path': valid_path, 'exact': exact, 'path_correct': path_correct,
          'wrong_cells': i16(wrong_cells), 'violations': i16(violations),
          'structure_errors': i16(structure_errors), 'path_cells': i16(path_cells), 'breaks': i16(breaks),
          'malformed': malformed, 'shortest_moves': shortest}


class MazeTask(Task):
  name = 'maze'
  scoring = ('valid solution: a shortest S -> G path marked on the maze, every other cell copied '
             '(utils.maze_solution_validity, main._maze_eval; the paper reports this one)')
  files_doc = {
    'metrics.npz': {
      'exact_sample, exact_argmax': "(P, S) 0/1 exact match of every token with the labelled solution "
                                    "(the lab's `correct`)",
      'path_correct_sample, path_correct_argmax': "(P, S) 0/1 every cell of the labelled path is marked "
                                                  "'o' (the lab's path_correct)",
      'valid_path_sample, valid_path_argmax': "(P, S) 0/1 the 'o' cells form a shortest path, other "
                                              "cells unchecked (the lab's valid_path)",
      'wrong_cells_sample, wrong_cells_argmax': '(P, S) cells whose decoded token differs from the '
                                                'labelled solution (> 0 for another shortest path)',
      'violations_sample, violations_argmax': '(P, S) violations of the decoded grid, checkable from the '
                                              'maze alone: structure errors + |path cells - (d - 1)| + '
                                              'breaks of the path (NOTATION.md §5 item 8); 0 iff correct',
    },
    'topk.npz': {'note': 'K = |V| = 6: the whole of p_hat, sorted'},
    'decodes.jsonl': ('one line per (problem, step 1..S, decoder): correct (valid solution), answer (the '
                      "decoded grid as side^2 characters '#', '.', 'S', 'G', 'o', '_' for the reserved "
                      "token; the lab's results.json 'generated' is these characters joined by spaces), "
                      'status (ok, or malformed: a reserved token), exact, path_correct, valid_path, '
                      'wrong_cells, violations and its terms structure_errors, path_cells, breaks'),
    'problems.jsonl': ('one line per problem: validation index, grid size, maze and labelled solution '
                       "(side^2 characters) and their tokens aligned with the slots (puzzle_tokens = the "
                       'maze; prompt_tokens, the prompt as fed, is the maze too), start and goal cells, shortest path length, final response (the lab\'s '
                       "'generated' format), and the final decode's scores"),
  }
  conventions = {'maze_slots': ("slot side * r + c is cell (r, c), rows from the top, side = 20; tokens "
                                "1 wall '#', 2 open '.', 3 start 'S', 4 goal 'G', 5 path 'o', 0 reserved; "
                                'the prompt is the same grid without the path')}

  def default_batch_size(self):
    return int(self.lab_values.get('maze.batch_size', 16))

  def prepare(self, n_examples, steps, temperature, batch_size, out):
    # The full dataset, as the lab's maze_eval reads it; the first N validation mazes are
    # recorded. Generated on first use, before the model takes the GPU (scripts/maze_data.py).
    import maze_data
    self.cache_dir = maze_data.CACHE
    _, config, _ = maze_data.full_dataset()
    self.dataset_dir = self.cache_dir / maze_data.dataset_dir_name(config)
    return [f'data.cache_dir={self.cache_dir}', f'sampler.steps={steps}',
            f'sampler.temperature_schedule=constant-{temperature:g}', f'maze.batch_size={batch_size}',
            f'loader.eval_batch_size={batch_size}', f'maze.max_examples={n_examples}',
            f'maze.output_dir={out}']

  def select(self, dataset, n_examples, tokenizer):
    import numpy as np
    n = min(n_examples, len(dataset))
    return n, np.full(n, tokenizer.prompt_len, dtype=np.int32)

  def prefix(self, dataset, batch, device, tokenizer, lab_main):  # as main._maze_eval
    import torch
    full = torch.stack([dataset[i]['input_ids'] for i in batch])
    padded = full[:, :tokenizer.prompt_len].to(device)
    return padded, torch.full((len(batch),), tokenizer.prompt_len, device=device)

  def answer(self, dataset, i, prompt_len, gen_len):  # the labelled solution, 400 tokens
    import torch
    return torch.as_tensor(dataset[i]['input_ids'])[prompt_len:prompt_len + gen_len].numpy().astype('int64')

  def score(self, out, dataset, tokenizer, config, n, steps, prompt_len, gen_len, dec_tokens,
            first_step=1):
    import numpy as np
    import torch
    start = time.perf_counter()
    seq = torch.stack([dataset[i]['input_ids'] for i in range(n)]).numpy().astype(np.int64)
    p0, side = tokenizer.prompt_len, tokenizer.grid_size
    maze, solution = seq[:, :p0], seq[:, p0:]
    cache = {}
    scores = {d: maze_scores(dec_tokens[d].astype(np.int64), maze, solution, tokenizer, cache)
              for d in DECODERS}
    chars = np.array([tokenizer._id_to_str.get(t, '?') for t in range(tokenizer.vocab_size)])
    grid_text = lambda toks: ''.join(chars[np.asarray(toks)])
    correct = {d: scores[d]['correct'].astype(np.int8) for d in DECODERS}
    inconsistent = sum(int((sc['correct'] != (sc['violations'] == 0)).sum()) for sc in scores.values())
    count_keys = ('exact', 'path_correct', 'valid_path', 'wrong_cells', 'violations',
                  'structure_errors', 'path_cells', 'breaks')
    with open(self.decodes_path(out, first_step), 'w') as f:
      for i in range(n):
        for k in range(steps):
          for decoder in DECODERS:
            sc = scores[decoder]
            f.write(json.dumps({
              'problem': i, 'step': k + first_step, 'decoder': decoder, 'correct': int(sc['correct'][i, k]),
              'answer': grid_text(dec_tokens[decoder][i, k]),
              'status': 'malformed' if sc['malformed'][i, k] else 'ok',
              **{c: int(sc[c][i, k]) for c in count_keys}}) + '\n')
    shortest = scores['sample']['shortest_moves']
    with self.problems_file(out, first_step) as f:
      for i in range(n):
        sc, fin = scores['sample'], dec_tokens['sample'][i, -1]
        cell = lambda t: [int(v) for v in divmod(int(np.flatnonzero(maze[i] == t)[0]), side)]
        f.write(json.dumps({
          'problem': i, 'dataset_index': self.index(i), 'split': 'validation', 'grid_size': side,
          'prompt_len': int(prompt_len[i]), 'gen_len': int(gen_len[i]),
          'maze': grid_text(maze[i]), 'solution': grid_text(solution[i]),
          'puzzle_tokens': maze[i].tolist(), 'solution_tokens': solution[i].tolist(),
          'prompt_tokens': maze[i].tolist(),
          'start': cell(tokenizer.start_id), 'goal': cell(tokenizer.goal_id),
          'shortest_path_moves': int(shortest[i]), 'shortest_path_cells': int(shortest[i]) + 1,
          'n_walls': int((maze[i] == tokenizer.wall_id).sum()),
          'final_correct': int(sc['correct'][i, -1]), 'final_exact': int(sc['exact'][i, -1]),
          'final_path_correct': int(sc['path_correct'][i, -1]),
          'final_valid_path': int(sc['valid_path'][i, -1]),
          'final_wrong_cells': int(sc['wrong_cells'][i, -1]),
          'final_violations': int(sc['violations'][i, -1]),
          'final_response': tokenizer.decode(fin),
          'question': tokenizer.decode(maze[i]),
          'response_ground_truth': tokenizer.decode(solution[i])}) + '\n')
    arrays = {}
    for d in DECODERS:
      for key in ('exact', 'path_correct', 'valid_path'):
        arrays[f'{key}_{d}'] = scores[d][key].astype(np.int8)
      for key in ('wrong_cells', 'violations'):
        arrays[f'{key}_{d}'] = scores[d][key]
    n_malformed = sum(int(scores[d]['malformed'].sum()) for d in DECODERS)
    final = {key: int(scores['sample'][key][:, -1].sum())
             for key in ('correct', 'valid_path', 'path_correct', 'exact')}
    print(f'[record] scored {n * steps * len(DECODERS)} decodes ({len(cache)} distinct) in '
          f'{time.perf_counter() - start:.1f} s; malformed grids: {n_malformed}; '
          f'violations/correct inconsistencies: {inconsistent}; final eta_raw decode: valid solution '
          f'{final["correct"]}, valid path {final["valid_path"]}, labelled path {final["path_correct"]}, '
          f'exact {final["exact"]} of {n}')
    meta = {
      'dataset_indices': [self.index(i) for i in range(n)], 'grid_size': side,
      'dataset': {'name': 'maze', 'split': 'validation', 'generator': str(config.data.generator),
                  'grid_size': int(config.data.grid_size), 'min_rating': int(config.data.min_rating),
                  'num_train': int(config.data.num_train), 'num_valid': int(config.data.num_valid),
                  'data_seed': int(config.data.data_seed), 'cache': str(self.dataset_dir.relative_to(ROOT))},
      'token_ids': {'reserved': tokenizer.blank_id, 'wall': tokenizer.wall_id, 'open': tokenizer.open_id,
                    'start': tokenizer.start_id, 'goal': tokenizer.goal_id, 'path': tokenizer.path_id},
      'final_scores': {**final, 'what': ("final eta_raw decode, the lab's four criteria: correct = "
                                          'valid_solution, valid_path, path_correct, exact (its `correct`)')},
      'malformed_decodes': n_malformed, 'violations_correct_inconsistencies': inconsistent,
      'distinct_decodes_scored': len(cache),
    }
    return correct, arrays, meta


TASKS = {t.name: t for t in (Gsm8kTask, SudokuTask, MazeTask)}

FILES_DOC = {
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
                        'and s-1; NaN at index 0 (step 1; its distances to step 0 are in step0.npz)',
    'sample_id': '(P, S, J) tokens of the eta_raw decode at step s',
  },
  'topk.npz': {'topk_logp, topk_id': '(P, S, J, K) top-K log-probabilities and tokens'},
  'step0.npz': {
    'note': ('step 0 = the input of the first pass as weights q_0 over the vocabulary at every '
             'generated slot (one-hot on z for --init tokens, the --init weights otherwise), '
             'recorded like a step: the arrays of metrics.npz and topk.npz without the step axis, '
             'with p_hat replaced by q_0'),
    'entropy, margin, top1_id, top2_id, top1_logp, top2_logp, sample_id': (
      '(P, J) as in metrics.npz, of q_0; tokens of zero weight are not candidates (id -1, '
      'log-weight -inf), so a one-hot q_0 has margin 1, entropy 0 and top2_id -1'),
    'topk_logp, topk_id': '(P, J, K) as in topk.npz, of q_0',
    'correct_sample, correct_argmax': '(P,) 1 if the decode of q_0 is correct: sample_id (z itself '
                                      'when q_0 is one-hot) and top1_id',
    'js_step1, tv_step1': '(P, J) JS divergence and TV distance between step 1 (p_hat of the first '
                          'pass) and step 0 (q_0): what js_prev and tv_prev would hold at index 0',
    'task scores': '(P,) the per-step scores of metrics.npz (wrong_cells_*, violations_*, ...) of '
                   'the step-0 decodes',
  },
  'decodes.jsonl': 'one line per (problem, step 1..S, decoder): correct, answer, status, '
                   'response text',
  'decodes_step0.jsonl': 'the same as decodes.jsonl for the decodes of step 0 (step: 0)',
  'problems.jsonl': 'one line per problem: question, ground truth, gold answer, prompt '
                    'length and prompt_tokens (the prompt as fed: [BOS] question separator), final '
                    'response, answer and correctness',
}
# Counts of a task's scoring kept in meta.json "step0" for the step-0 decodes.
STEP0_SCORING_KEYS = ('distinct_responses_scored', 'answer_correct_inconsistencies', 'malformed_decodes',
                      'violations_correct_inconsistencies', 'distinct_decodes_scored')
CONVENTIONS = {
  'step': 'array index s = 0..S-1 is pass s+1 of S; in the paper it is the pass at time '
          't_n with n = S - s (input c_{t_n}); t[s] is that time. Step 0, the input c_N of the '
          'first pass, is in step0.npz and decodes_step0.jsonl',
  'slot': 'array index j = 0..gen_len-1 is sequence position prompt_len + j; '
          'entries with j >= gen_len are padding (NaN or -1; see gen_mask)',
  'units': 'natural log (nats) for entropy, log-probabilities and JS; TV in [0, 1]',
  'precision': 'metrics computed in float64 from the bf16 logits g(h) after the '
               "sampler's bf16 division by T; stored as float32",
}


# ============================================================================== main
def write_meta(out, meta):
  """Publish the queue's completion marker after the other files are written."""
  pending = out / 'meta.json.tmp'
  pending.write_text(json.dumps(meta, indent=1))
  pending.replace(out / 'meta.json')


def main():
  args = parse_args()
  if args.list or not args.model:
    registry.print_list(sys.stdout if args.list else sys.stderr)
    sys.exit(0 if args.list else 'record_trajectories.py: give a model (see the list above)')
  model = registry.get(args.model)
  start = datetime.datetime.now()
  if model.task not in TASKS:
    raise SystemExit(f'Model {model.name}: task {model.task!r} (mode= of {model.script.name}) is '
                     f'not supported yet; tasks: {", ".join(TASKS)} (AGENT_DOCUMENTATION.md §4.7)')
  lab_overrides = lab_script_overrides(model.script)
  lab_values = dict(o.split('=', 1) for o in lab_overrides)
  task = TASKS[model.task](model, lab_values, args)
  ckpt = Path(args.ckpt).resolve() if args.ckpt else model.checkpoint
  if not ckpt.is_file():
    raise SystemExit(f'Missing checkpoint {ckpt}; download it with '
                     f'scripts/download.sh {model.name}')
  ckpt_source = None if args.ckpt else model.source()
  n_examples = args.num_examples if task.ids is None else len(task.ids)
  temperature = args.temperature
  steps = args.steps or lab_default_steps(model.script)
  batch_size = args.batch_size or task.default_batch_size()
  p2_bundles = None   # settled and wrong detection, part 2: {version: per-slot bundle}
  if args.p2_route_b is not None:
    p2_bundles = {}
    for item in args.p2_route_b:
      version, sep, bundle = item.partition('=')
      if not sep or not version or version in p2_bundles or not Path(bundle).is_file():
        raise SystemExit(f'--p2-route-b: expected VERSION=MODELS with distinct versions and existing files, got {item}')
      p2_bundles[version] = Path(bundle)
  study_mode = args.route_a or args.route_b is not None or p2_bundles is not None
  if args.sample_hidden and (not args.route_a or steps < 4):
    raise SystemExit('--sample-hidden needs --route-a and at least four passes')
  if args.route_b and (args.repeat_from is None or args.out_dir is None):
    raise SystemExit('--route-b needs --repeat-from and --out-dir')
  if args.repeat_from and not (args.route_b or p2_bundles):
    raise SystemExit('--repeat-from needs --route-b or --p2-route-b')
  if p2_bundles is not None and args.out_dir is None:
    raise SystemExit('--p2-route-b needs --out-dir')
  if args.p2_part1_route_b is not None and (p2_bundles is None or args.repeat_from is not None
                                            or not args.p2_part1_route_b.is_file()):
    raise SystemExit('--p2-part1-route-b needs --p2-route-b on a new recording (no --repeat-from) and an existing file')
  if study_mode and (steps < 1 or not math.isfinite(temperature) or temperature <= 0 or args.topk < 2):
    raise SystemExit('Route A and Route B need positive steps and temperature and --topk of at least 2')
  update_fn, update_formula = STATE_UPDATES[args.state_update]
  init_fn, init_formula = INITS[args.init]
  time_lab_passes, time_value, time_formula = time_schedule(args.time, steps)
  if time_value is not None and update_fn is not None:
    raise SystemExit(f'--time {args.time} needs --state-update law: the {args.state_update} update '
                     "reads the time grid, which --time changes")
  replicas = task.replicas
  if batch_size % replicas:
    raise SystemExit(f'--replicas {replicas}: the batch size ({batch_size}) must be a multiple of it, '
                     'so that the replicas of a problem share a batch')
  if args.probe_train < 0:
    raise SystemExit('--probe-train: expected the number of training draws, at least 1')
  if (args.probe_train or args.probe_time) and (update_fn is not None or init_fn is not None):
    raise SystemExit('--probe-train / --probe-time: only with the lab\'s sampler (--state-update law, '
                     '--init tokens)')
  if args.probe_time and replicas > 1:
    raise SystemExit('--probe-time: without --replicas (each row is one problem)')
  variant = (('' if args.init == 'tokens' else f'_{args.init}init')
             + ('' if args.state_update == 'law' else f'_{args.state_update}')
             + time_tag(args.time)
             + (f'_probetrain{args.probe_train}' if args.probe_train else '')
             + ('_probetime' if args.probe_time else '')
             + ('_route-a' if args.route_a else '')
             + ('_p2' if p2_bundles is not None else ''))
  subset = ('' if task.base_ids is None else
            '_ids' + hashlib.sha1(json.dumps(task.base_ids).encode()).hexdigest()[:8])
  n_tag = f'{n_examples}' if replicas == 1 else f'{n_examples // replicas}x{replicas}'
  tag = args.tag or (f'steps{steps}_T{temperature:g}_n{n_tag}{subset}_bs{batch_size}_'
                     f'seed{args.seed}{variant}_{start:%Y%m%d-%H%M%S}')
  out = Path(args.out_dir) if args.out_dir else ROOT / 'raw_data' / model.name / tag
  out.mkdir(parents=True, exist_ok=False)
  log_file = open(out / 'run.log', 'w')
  sys.stdout = Tee(sys.__stdout__, log_file)
  sys.stderr = Tee(sys.__stderr__, log_file)
  print(f'[record] {start:%Y-%m-%d %H:%M:%S} {model.name} -> {out}')
  cache_lock = nullcontext()
  if study_mode and isinstance(task, Gsm8kTask):
    from filelock import FileLock
    # Several settings of one chunk can start together, including the first use of B4.
    cache_lock = FileLock(str(task.subset_cache(n_examples) / '.record_trajectories.lock'))
  with cache_lock:
    task_overrides = task.prepare(n_examples, steps, temperature, batch_size, out)

  import numpy as np
  import torch
  import lightning as L
  from hydra import compose, initialize_config_dir
  from omegaconf import OmegaConf
  import main as lab_main  # registers the lab's OmegaConf resolvers; provides _pad_prefix_batch
  import algo
  import dataloader
  import samplers
  from models.dit_loop import apply_temperature

  overrides = lab_overrides + [f'eval.checkpoint_path={ckpt}'] + task_overrides + [
    'trainer.num_nodes=1', 'trainer.devices=1', f'seed={args.seed}']
  with initialize_config_dir(config_dir=str(LAB / 'configs'), version_base=None):
    config = compose(config_name='config', overrides=overrides)
  if config.sampler.predictor != 'law' or config.sampler.steps_policy != 'full':
    raise SystemExit('expected the LAW sampler with steps_policy=full')
  (out / 'config.yaml').write_text(OmegaConf.to_yaml(config, resolve=False))

  # The order of main.main() then main._gsm8k_eval() (or _sudoku_eval()), so that the
  # global RNG streams match the lab's evaluation.
  if config.allow_tf32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
  if config.cudnn_benchmark:
    torch.backends.cudnn.benchmark = True
  torch.set_grad_enabled(False)
  L.seed_everything(config.seed)
  tokenizer = dataloader.get_tokenizer(config)
  L.seed_everything(config.seed)  # _gsm8k_eval / _sudoku_eval: seed + global_rank (0)
  device = torch.device('cuda')
  study = reference = None
  if study_mode:
    sys.path.append(str(ROOT))
    from experiments_pablo.settled_wrong_detection.lib import hidden_states
    study_settings = {
      'model': model.name, 'checkpoint': str(ckpt), 'checkpoint_source': ckpt_source,
      'checkpoint_bytes': ckpt.stat().st_size, 'lab_git': git_head(LAB),
      'problem_ids': task.ids, 'num_examples': n_examples, 'replicas': replicas,
      'steps': steps, 'temperature': temperature, 'seed': int(config.seed), 'batch_size': batch_size,
      'metrics': args.metrics, 'topk': args.topk, 'init': args.init, 'state_update': args.state_update,
      'ema': not config.eval.disable_ema, 'decoder_final': config.sampler.noise_removal,
      'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
    }
    if args.route_b or (p2_bundles is not None and args.repeat_from is not None):
      # Part 2's replays (mode third) also repeat the version-1 first recordings of part 1.
      reference = hidden_states.replay_reference(args.repeat_from, study_settings)
  import law_compact
  if law_compact.is_compact(ckpt):
    model_ = law_compact.load_compact(algo.LAW, ckpt, config=config, tokenizer=tokenizer)
  else:
    model_ = algo.LAW.load_from_checkpoint(str(ckpt), tokenizer=tokenizer, config=config,
                                           strict=config.eval.strict_loading, map_location='cpu')
  gc.collect()  # CPU loading + gc: see shims/law_local_main.py
  model_.to(device)
  if config.eval.disable_ema:
    model_.ema = None
  model_._eval_mode()  # EMA weights into the backbone, eval mode
  if init_fn is not None and getattr(model_.backbone, 'loop_mode_embed', None) is not None:
    # A carry at the first pass also flips the adaLN loop-mode flag (dit.py forward).
    raise SystemExit(f'--init {args.init}: this model has model.mode_embedding, so a carry at '
                     'the first pass would also change its loop-mode conditioning')
  with cache_lock:
    dataset = task.view(dataloader.get_dataset(config, tokenizer, mode='valid'))

  n, prompt_len = task.select(dataset, n_examples, tokenizer)
  ctx = model_.num_tokens
  vocab = model_.vocab_size
  topk = min(args.topk, vocab)
  gen_len = ctx - prompt_len
  if study_mode and (not n or gen_len.min() < 1 or n != n_examples):
    raise SystemExit('the study needs at least one generated slot and a row for every requested problem')
  slots = int(gen_len.max())
  batched = args.metrics == 'batched'
  if batched and len(set(prompt_len.tolist())) != 1:
    raise SystemExit(f'--metrics batched needs every problem to have the same prompt length (Sudoku, '
                     f'Maze); these {task.name} prompts have {prompt_len.min()}..{prompt_len.max()} tokens')
  print(f'[record] {task.name}: {n} problems, {steps} steps, T={temperature:g}, batch {batch_size}, '
        f'|V|={vocab}, context {ctx}, generated slots {gen_len.min()}..{gen_len.max()}, '
        f'state update {args.state_update}, init {args.init}, time {args.time}, metrics {args.metrics}')

  # Arrays indexed (problem, step, slot): slot j is generated position prompt_len + j.
  metric_dtype = np.float32 if study_mode else np.float64
  entropy = np.full((n, steps, slots), np.nan, dtype=metric_dtype)
  margin = np.full((n, steps, slots), np.nan, dtype=metric_dtype)
  topk_logp = np.full((n, steps, slots, topk), np.nan, dtype=np.float32)
  topk_id = np.full((n, steps, slots, topk), -1, dtype=np.int32)
  sample_id = np.full((n, steps, slots), -1, dtype=np.int32)
  js_prev = np.full((n, steps, slots), np.nan, dtype=np.float32)
  tv_prev = np.full((n, steps, slots), np.nan, dtype=np.float32)
  # Step 0, the first pass's input (step0.npz): the same quantities without the step axis.
  entropy0 = np.full((n, slots), np.nan)
  margin0 = np.full((n, slots), np.nan)
  topk_logp0 = np.full((n, slots, topk), np.nan, dtype=np.float32)
  topk_id0 = np.full((n, slots, topk), -1, dtype=np.int32)
  sample0 = np.full((n, slots), -1, dtype=np.int32)
  js_step1 = np.full((n, slots), np.nan, dtype=np.float32)   # JS(p_1, q_0)
  tv_step1 = np.full((n, slots), np.nan, dtype=np.float32)
  t_grid = None
  step_seconds = []
  metric_seconds = []
  nfe = []

  if study_mode and p2_bundles is not None:
    study = hidden_states.HiddenStatesV2(out, model_.backbone, prompt_len, gen_len, steps, temperature,
                                         p2_bundles, args.p2_part1_route_b, device)
  elif study_mode:
    study = hidden_states.HiddenStates(out, model_.backbone, prompt_len, gen_len, steps,
                                       temperature, args.seed, args.sample_hidden, args.route_b, device)
  if study_mode:
    untempered = np.full_like(entropy, np.nan)
    prompt_ids = np.zeros((n, int(prompt_len.max())), dtype=np.int32)
    study_metrics = {'top1_id': topk_id[..., 0], 'top1_logp': topk_logp[..., 0],
                     'top2_logp': topk_logp[..., 1], 'entropy': entropy, 'margin': margin,
                     'js_prev': js_prev, 'tv_prev': tv_prev, 'entropy_untempered': untempered}
    study_step0 = {'top1_id': topk_id0[..., 0], 'js_step1': js_step1, 'tv_step1': tv_step1}

  hooks_on = [True]   # the probes' passes pause the hooks below (they read their own outputs)
  captured = []
  hook = model_.backbone.output_layer.register_forward_hook(
    lambda module, inputs, output: captured.append(output) if hooks_on[0] else None)
  # The transformer's input at every pass, checked against the state the update intends.
  block_inputs = []
  in_hook = model_.backbone.blocks[0].register_forward_pre_hook(
    lambda module, inputs: block_inputs.append(inputs[0].detach().clone()) if hooks_on[0] else None)
  hidden_last = [None]  # --probe-train: h of the sampler's latest pass, the LM head's input
  h_hook = None
  probe_train = probe_time = probe_settings = None
  if args.probe_train or args.probe_time:
    import probes  # scripts/probes.py
    probe_settings = probes.training_settings(ckpt)
    probes.check_settings(probe_settings)
    answer_of = lambda row: task.answer(dataset, row, int(prompt_len[row]), int(gen_len[row]))
    full_p = vocab <= 64   # all of p_hat for Sudoku and Maze
    print(f"[record] probes: training settings from the checkpoint: p(two passes) "
          f"{probe_settings['p_two_passes']:g}, delta {probe_settings['delta']:.6g}, rho "
          f"{probe_settings['rho']:g}, noise {probe_settings['noise']['type']} eps "
          f"{probe_settings['noise']['eps']:g}, sampling_eps {probe_settings['sampling_eps']:g}")
  if args.probe_train:
    probe_train = probes.TrainProbe(model_, task.name, config.seed, args.probe_train, replicas, temperature,
                                    probe_settings, steps, n // replicas, slots, full_p, consecutive_js_tv)
    h_hook = model_.backbone.output_layer.register_forward_pre_hook(
      lambda module, inputs: hidden_last.__setitem__(0, inputs[0]) if hooks_on[0] else None)
    print(f'[record] --probe-train {args.probe_train}: {len(probe_train.passes)} probed passes, '
          f'{len(probe_train.pairs)} pairs per problem')
  if args.probe_time:
    probe_time = probes.TimeProbe(model_, task.name, config.seed, temperature, probe_settings, steps, n,
                                  slots, full_p, consecutive_js_tv)
    print(f'[record] --probe-time: {len(probe_time.inputs)} inputs (C and H at k = '
          f'{probe_time.ks}), {len(probes.TIMES) + 1} times each')

  def paused(fn, *fn_args):
    """Run a probe with the recorder's hooks paused."""
    hooks_on[0] = False
    try:
      return fn(*fn_args)
    finally:
      hooks_on[0] = True

  state_dev = []                                                  # per pass, relative
  embed = model_.backbone.vocab_embed.matrix                      # E, |V| x d
  private_rng = torch.Generator(device=device)
  private_rng.manual_seed(1_000_003 + config.seed)  # intermediate decodes only
  init_rng = torch.Generator(device=device)
  init_rng.manual_seed(2_000_003 + config.seed)     # --init noise only
  step0_rng = torch.Generator(device=device)
  step0_rng.manual_seed(3_000_003 + config.seed)    # sampled decode of step 0 (--init other than tokens)
  init_entropy, init_top = [], []                   # of the initial weights q, per generated slot

  sampling_start = time.perf_counter()
  for b0 in range(0, n, batch_size):
    batch = list(range(b0, min(n, b0 + batch_size)))
    padded, lengths = task.prefix(dataset, batch, device, tokenizer, lab_main)
    if study is not None:
      study.begin_batch(b0, b0 + len(batch), device)
      prompt_ids[study.rows, :padded.shape[1]] = padded.int().cpu().numpy()
    prev_logp = [None] * len(batch)                                # log p_hat at step k-1
    # == model.generate_samples(...) == samplers.run_sampler(...), unrolled.
    state = model_.sampler.init_state(model_, len(batch), num_steps=config.sampler.steps,
                                      eps=1e-5, prefix_tokens=padded, prefix_lengths=lengths)
    if len(state.timesteps) - 1 != steps:
      raise SystemExit('unexpected number of sampling steps')
    state.timesteps = time_grid(state.timesteps, time_lab_passes, time_value, eps=1e-5)  # --time
    t_grid = state.timesteps[:steps].double().cpu().numpy()
    if p2_bundles is not None:
      study.set_times(t_grid)                                       # part 2's per-slot models read t_s
    times = state.timesteps.double().cpu().tolist()                # t of pass k = times[k]
    valid = state.trajectory.valid_tokens                           # (B, ctx), 1 = generated
    if init_fn is None:
      c_t = embed[state.trajectory.xt]                              # c_N = E(z), first input
      intended = c_t.double()
      init_logq = None
    else:                                                           # c_N = q E, as a carry
      c_t, intended, ent, top, init_logq = initial_state(init_fn, embed, state.trajectory.xt,
                                                         valid, temperature, init_rng)
      state.trajectory = dataclasses.replace(state.trajectory, carry=c_t)
      init_entropy.append(ent)
      init_top.append(top)
    # Step 0: the first pass's input c_N = q_0 E as weights q_0 over the vocabulary at every
    # generated slot, one-hot on z or the --init weights. Recorded like a step, and the
    # "previous step" of step 1's JS and TV. Only reads the state; draws only from step0_rng.
    for bi, i in enumerate(batch):
      p0, g = int(prompt_len[i]), int(gen_len[i])
      if init_logq is None:
        logq = torch.full((g, vocab), -math.inf, dtype=torch.float64, device=device)
        logq.scatter_(-1, state.trajectory.xt[bi, p0:p0 + g, None], 0.0)
      else:
        logq = init_logq[bi]
      if logq.shape != (g, vocab):
        raise SystemExit(f'step 0: weights of shape {tuple(logq.shape)}, expected {(g, vocab)}')
      rec = step0_record(logq, topk, None if init_logq is None else step0_rng)
      entropy0[i, :g] = rec['entropy'].cpu().numpy()
      margin0[i, :g] = rec['margin'].cpu().numpy()
      topk_logp0[i, :g] = rec['topk_logp'].float().cpu().numpy()
      topk_id0[i, :g] = rec['topk_id'].int().cpu().numpy()
      sample0[i, :g] = rec['sample_id'].int().cpu().numpy()
      prev_logp[bi] = logq
      del rec, logq
    del init_logq
    if batched:  # (B, g, V): every problem of the batch has the same g
      prev_logp = torch.stack(prev_logp)
    # The probes' inputs of this batch (they read the prompt and the answer, never the RNG).
    for probe in (probe_train, probe_time):
      if probe is not None:
        paused(probe.begin_batch, b0, len(batch), state.trajectory.xt, valid, prompt_len, gen_len,
               answer_of, task.index)
    k = 0
    while not state.done:
      captured.clear()
      block_inputs.clear()
      if study is not None:
        study.begin_pass(k + 1)
      torch.cuda.synchronize()
      tick = time.perf_counter()
      state = model_.sampler.step(model_, state)
      c0_hat = None if state.done else state.trajectory.carry      # p_hat E, for pass k+1
      if update_fn is not None and not state.done:
        c_t = updated_state(update_fn, c_t, c0_hat, valid, times[k], times[k + 1])
        state.trajectory = dataclasses.replace(state.trajectory, carry=c_t)
      torch.cuda.synchronize()
      step_seconds.append(time.perf_counter() - tick)
      tick = time.perf_counter()                                    # the metrics of this step
      if len(captured) != 1 or len(block_inputs) != 1:
        raise SystemExit(f'expected one backbone pass per step, saw {len(captured)} LM-head '
                         f'and {len(block_inputs)} first-block calls')
      logits = captured.pop()                                       # (B, ctx, V) bf16, g(h)
      last = state.done
      if last != (k == steps - 1):
        raise SystemExit('sampler finished at an unexpected step')
      # State check: what pass k received vs what was intended, then the intended input of
      # pass k+1, recomputed in float64 from pass k's actual input and the lab's carry.
      x = block_inputs.pop().double()
      state_dev.append(float((x - intended).abs().max() / intended.abs().max()))
      if state_dev[-1] > 1e-5:
        raise SystemExit(f'state check failed at pass {k + 1}: the transformer input differs '
                         f'from the intended state by {state_dev[-1]:.2e} (relative)')
      if not last:
        intended = (c0_hat.double() if update_fn is None else updated_state(
          update_fn, x, c0_hat.double(), valid, times[k], times[k + 1]))
      del x
      if batched:
        # --metrics batched: the per-problem loop below, for the whole batch at once. Every op is
        # per slot (row of |V| values), so each value is the loop's; the private RNG is still drawn
        # once per problem, in batch order and with the loop's shape, so the decodes are too.
        rows = slice(batch[0], batch[-1] + 1)
        p0, g = int(prompt_len[batch[0]]), int(gen_len[batch[0]])
        scaled = apply_temperature(logits[:, p0:], temperature)     # (B, g, V) bf16, as the sampler
        logp = torch.log_softmax(scaled.double(), dim=-1)           # log p_hat, float64
        entropy[rows, k, :g] = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
        top_lp, top_id = logp.topk(topk, dim=-1)
        if study is not None:
          top_id = hidden_states.argmax_first(scaled, top_id)
          untempered[rows, k, :g] = (entropy[rows, k, :g] if temperature == 1 else
                                     hidden_states.entropy_untempered(logits[:, p0:]).cpu().numpy())
        margin[rows, k, :g] = (top_lp[..., 0].exp() - top_lp[..., 1].exp()).cpu().numpy()
        topk_logp[rows, k, :g] = top_lp.float().cpu().numpy()
        topk_id[rows, k, :g] = top_id.int().cpu().numpy()
        js, tv = consecutive_js_tv(logp.reshape(-1, vocab), prev_logp.reshape(-1, vocab),
                                   chunk=max(128, (1 << 24) // vocab))
        js, tv = js.reshape(len(batch), g).cpu().numpy(), tv.reshape(len(batch), g).cpu().numpy()
        if k == 0:                                                  # step 1 vs step 0, the input
          js_step1[rows, :g], tv_step1[rows, :g] = js, tv
        else:
          js_prev[rows, k, :g], tv_prev[rows, k, :g] = js, tv
        prev_logp = logp
        if last:
          tokens = state.xt[:, p0:]                                 # the run's own decodes
        else:  # eta_raw as in LAWSampler.step: Gumbel-max on bf16 probabilities
          probs = scaled.log_softmax(-1).exp()
          u = torch.stack([torch.rand(probs.shape[1:], generator=private_rng, device=device,
                                      dtype=probs.dtype) for _ in batch])
          tokens = samplers.sample_categorical(probs, gumbel_noise=1e-10 - (u + 1e-10).log())
          del probs, u
        sample_id[rows, k, :g] = tokens.int().cpu().numpy()
        del scaled, top_lp, top_id, js, tv
      for bi, i in enumerate([] if batched else batch):
        p0, g = int(prompt_len[i]), int(gen_len[i])
        lg = logits[bi, p0:]                                        # generated slots only
        scaled = apply_temperature(lg, temperature)                 # bf16, as the sampler
        logp = torch.log_softmax(scaled.double(), dim=-1)           # log p_hat, float64
        entropy[i, k, :g] = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
        top_lp, top_id = logp.topk(topk, dim=-1)
        if study is not None:
          top_id = hidden_states.argmax_first(scaled, top_id)
          untempered[i, k, :g] = (entropy[i, k, :g] if temperature == 1 else
                                  hidden_states.entropy_untempered(lg).cpu().numpy())
        margin[i, k, :g] = (top_lp[:, 0].exp() - top_lp[:, 1].exp()).cpu().numpy()
        topk_logp[i, k, :g] = top_lp.float().cpu().numpy()
        topk_id[i, k, :g] = top_id.int().cpu().numpy()
        js, tv = consecutive_js_tv(logp, prev_logp[bi])
        if k == 0:                                                  # step 1 vs step 0, the input
          js_step1[i, :g], tv_step1[i, :g] = js.cpu().numpy(), tv.cpu().numpy()
        else:
          js_prev[i, k, :g], tv_prev[i, k, :g] = js.cpu().numpy(), tv.cpu().numpy()
        prev_logp[bi] = logp
        if last:
          tokens = state.xt[bi, p0:]                                # the run's own decode
        else:  # eta_raw as in LAWSampler.step: Gumbel-max on bf16 probabilities
          probs = scaled.log_softmax(-1).exp()
          u = torch.rand(probs.shape, generator=private_rng, device=device, dtype=probs.dtype)
          tokens = samplers.sample_categorical(probs, gumbel_noise=1e-10 - (u + 1e-10).log())
        sample_id[i, k, :g] = tokens.int().cpu().numpy()
        del lg, scaled, top_lp, top_id
      if study is not None:
        study.end_pass(study_metrics, study_step0)
      metric_seconds.append(time.perf_counter() - tick)             # synced by the last .cpu()
      # Probes of pass k + 1, after the recorder's own reading of it (scripts/probes.py). They
      # keep their own time (meta.json probe_train / probe_time 'seconds'), not in metric_seconds.
      if probe_train is not None and k in probe_train.index:
        paused(probe_train.probe, k, state.timesteps[k], logits, hidden_last[0])
      if probe_time is not None:
        paused(probe_time.after_pass, k, logits, state)
      hidden_last[0] = None
      del logits
      k += 1
    nfe.append(model_.sampler.metadata(state)['nfe'])
    print(f'[record] batch {b0 // batch_size + 1}: problems {batch[0]}..{batch[-1]} sampled, '
          f'{np.mean(step_seconds[-steps:]):.3f} s/step in the sampler, '
          f'{np.mean(metric_seconds[-steps:]):.3f} s/step in the metrics')
    del prev_logp, state, padded, lengths, valid, c_t, intended, c0_hat
    gc.collect()
    torch.cuda.empty_cache()
  hook.remove()
  in_hook.remove()
  if h_hook is not None:
    h_hook.remove()
  gpu_seconds = time.perf_counter() - sampling_start
  peak_gib = torch.cuda.max_memory_allocated() / 2**30
  print(f'[record] GPU stage done in {gpu_seconds:.0f} s, peak {peak_gib:.2f} GiB allocated')
  print(f'[record] state check ({args.init} init, {args.state_update} update): every pass got '
        f'the intended state, max relative deviation {max(state_dev):.1e} over '
        f'{len(state_dev)} passes')

  study_meta = None
  if study is not None:
    hashes = hidden_states.trajectory_hashes({
      'prompt_ids': prompt_ids, 'prompt_len': prompt_len, 'gen_len': gen_len, 't': t_grid,
      'topk_id': topk_id, 'topk_logp': topk_logp, 'sample_id': sample_id, 'margin': margin,
      'entropy': entropy, 'entropy_untempered': untempered, 'js_prev': js_prev, 'tv_prev': tv_prev,
      'topk_id0': topk_id0, 'topk_logp0': topk_logp0, 'sample_id0': sample0,
      'entropy0': entropy0, 'margin0': margin0, 'js_step1': js_step1, 'tv_step1': tv_step1,
    })
    if p2_bundles is not None:
      study_meta = {'version': hidden_states.VERSION_2, 'mode': 'third' if reference else 'first_v2',
                    'settings': study_settings, 'passes': study.passes.tolist(),
                    'trajectory_hashes': hashes, 'sample_hidden': False, **study.bundles_meta()}
    else:
      study_meta = {'version': hidden_states.VERSION, 'mode': 'second' if reference else 'first',
                    'settings': study_settings, 'passes': study.passes.tolist(),
                    'trajectory_hashes': hashes, 'sample_hidden': args.sample_hidden}
    if reference is not None:
      hidden_states.check_replay(reference, hashes)
      study.finish()
      end = datetime.datetime.now()
      study_meta.update(repeat_from=str(args.repeat_from.resolve()))
      if p2_bundles is None:
        study_meta.update(route_b_models=str(args.route_b.resolve()),
                          route_b_models_sha256=study.route_b.sha256)
      write_meta(out, {
        'model': model.name, 'task': task.name, 'num_problems': n, 'problem_ids': task.ids,
        'steps': steps, 'temperature': temperature, 'seed': args.seed, 'batch_size': batch_size,
        'started': f'{start:%Y-%m-%d %H:%M:%S}', 'finished': f'{end:%Y-%m-%d %H:%M:%S}',
        'duration_s': round((end - start).total_seconds(), 1),
        'gpu_stage_s': round(gpu_seconds, 1), 'peak_gpu_gib': round(peak_gib, 2),
        'accuracy_final': reference['accuracy_final'], 'versions': reference['versions'],
        'machine': {'host': os.uname().nodename, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')},
        'command': ' '.join([sys.executable] + sys.argv), 'settled_wrong_detection': study_meta,
      })
      written = 'route_a.npz and route_b.npz' if p2_bundles is not None else 'route_b.npz'
      print(f'[record] trajectory matches {args.repeat_from}; wrote {written} in {out}')
      return
    study.finish()

  init_stats = None
  if init_fn is not None:
    ent, top = torch.cat(init_entropy).numpy(), torch.cat(init_top).numpy()
    init_stats = {
      'slots': int(ent.size),
      'entropy_nats_mean': round(float(ent.mean()), 4),
      'entropy_nats_median': round(float(np.median(ent)), 4),
      'effective_tokens_mean': round(float(np.exp(ent).mean()), 2),
      'top_weight_mean': round(float(top.mean()), 4),
      'top_weight_median': round(float(np.median(top)), 4),
      'top_weight_p10_p90': [round(float(v), 4) for v in np.percentile(top, [10, 90])],
      'what': ('over the generated slots of all problems: entropy H(q) in nats of the initial '
               'weights q, exp(H) as an effective number of tokens, and the largest weight max q'),
    }
    print(f'[record] initial weights q: entropy {init_stats["entropy_nats_mean"]:.2f} nats '
          f'(about {init_stats["effective_tokens_mean"]:.1f} tokens), top weight '
          f'{init_stats["top_weight_mean"]:.3f} on average, over {init_stats["slots"]} slots')

  scoring_start = time.perf_counter()
  dec_tokens = {'sample': sample_id, 'argmax': topk_id[..., 0]}
  correct, extra_arrays, extra_meta = task.score(out, dataset, tokenizer, config, n, steps,
                                                 prompt_len, gen_len, dec_tokens)
  print('[record] step 0 (the first pass\'s input): scoring its decodes')
  correct0, extra0, meta0 = task.score(out, dataset, tokenizer, config, n, 1, prompt_len, gen_len,
                                       {'sample': sample0[:, None], 'argmax': topk_id0[:, None, :, 0]},
                                       first_step=0)
  scoring_seconds = time.perf_counter() - scoring_start

  gen_mask = np.arange(slots)[None, :] < gen_len[:, None]
  np.savez_compressed(
    out / 'metrics.npz',
    problem=np.arange(n, dtype=np.int32), prompt_len=prompt_len, gen_len=gen_len.astype(np.int32),
    gen_mask=gen_mask, t=t_grid,
    correct_sample=correct['sample'], correct_argmax=correct['argmax'],
    top1_id=topk_id[..., 0], top2_id=topk_id[..., 1],
    top1_logp=topk_logp[..., 0], top2_logp=topk_logp[..., 1],
    margin=margin.astype(np.float32), entropy=entropy.astype(np.float32),
    js_prev=js_prev, tv_prev=tv_prev, sample_id=sample_id, **extra_arrays,
    **({} if study is None else {'entropy_untempered': untempered}))
  np.savez_compressed(out / 'topk.npz', topk_logp=topk_logp, topk_id=topk_id)
  np.savez_compressed(
    out / 'step0.npz',
    correct_sample=correct0['sample'][:, 0], correct_argmax=correct0['argmax'][:, 0],
    top1_id=topk_id0[..., 0], top2_id=topk_id0[..., 1],
    top1_logp=topk_logp0[..., 0], top2_logp=topk_logp0[..., 1],
    margin=margin0.astype(np.float32), entropy=entropy0.astype(np.float32),
    js_step1=js_step1, tv_step1=tv_step1, sample_id=sample0,
    topk_logp=topk_logp0, topk_id=topk_id0, **{k: v[:, 0] for k, v in extra0.items()})
  if probe_train is not None:
    np.savez_compressed(out / 'probe_train.npz', **probe_train.a)
  if probe_time is not None:
    np.savez_compressed(out / 'probe_time.npz', **probe_time.a)

  end = datetime.datetime.now()
  acc_sample = correct['sample'].mean(0)
  acc_argmax = correct['argmax'].mean(0)
  files_doc = {k: (dict(v) if isinstance(v, dict) else v) for k, v in FILES_DOC.items()}
  for k, v in task.files_doc.items():
    if isinstance(v, dict):
      files_doc[k].update(v)
    else:
      files_doc[k] = v
  for probe, name in ((probe_train, 'probe_train.npz'), (probe_time, 'probe_time.npz')):
    if probe is not None:
      files_doc[name] = probes.FILES_DOC[name]
  if study is not None:
    files_doc['metrics.npz']['entropy_untempered'] = '(P, S, J) entropy in nats of softmax(g(h))'
    files_doc['route_a.npz'] = 'four pooled hidden-state vectors per problem and grid pass'
    if p2_bundles is not None:
      files_doc['route_a.npz'] = ('nine pooled hidden-state vectors per problem and grid pass: mean, max and min '
                                  'over the generated slots, then over the layers')
      files_doc['route_b.npz'] = ("part 2's per-slot logits pooled by mean, max and min over the generated slots, "
                                  'per problem, grid pass, version (bundle), per-slot model and horizon')
      if args.p2_part1_route_b is not None:
        files_doc['route_b_part1.npz'] = "part 1's Route B features (mean and max per horizon) of part 1's bundle"
    if args.sample_hidden:
      files_doc['hidden.npy'] = 'float16 block outputs of the generated slots at four passes per problem'
      files_doc['hidden_index.npz'] = 'four sampled passes and offsets into the slot axis of hidden.npy'
  meta = {
    'description': f'Per-step LAW sampling trajectories of {model.name} ({task.name}'
                   + ('' if init_fn is None else f', {args.init} initial state')
                   + ('' if update_fn is None else f', {args.state_update} state update')
                   + ('' if time_value is None else f', time conditioning {args.time}')
                   + '; stopping-time study). Definitions: NOTATION.md; file '
                   'layout: AGENT_DOCUMENTATION.md §5.2.',
    'started': f'{start:%Y-%m-%d %H:%M:%S}', 'finished': f'{end:%Y-%m-%d %H:%M:%S}',
    'duration_s': round((end - start).total_seconds(), 1),
    'gpu_stage_s': round(gpu_seconds, 1), 'scoring_s': round(scoring_seconds, 1),
    'mean_sampler_step_s': round(float(np.mean(step_seconds)), 4),
    'mean_metrics_step_s': round(float(np.mean(metric_seconds)), 4),
    'command': ' '.join([sys.executable] + sys.argv),
    'model': model.name, 'task': task.name, 'setting': model.lab_script,
    'lab_script': str(model.script.relative_to(ROOT)),
    'checkpoint': str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
    'checkpoint_bytes': ckpt.stat().st_size, 'checkpoint_source': ckpt_source,
    'hydra_overrides': overrides,
    'num_problems': n,
    'problem_ids': task.ids,
    'problem_selection': ('the first num_problems problems of the evaluation set' if task.ids is None
                          else 'the evaluation-set indices problem_ids (--problems), in this order: '
                               'row i of every array is problem_ids[i]'
                               + ('' if replicas == 1 else
                                  f'; each problem fills {replicas} consecutive rows (--replicas)')),
    **({} if replicas == 1 else {
      'replicas': replicas, 'num_distinct_problems': n // replicas,
      'replica_layout': (f'row j of every array is problem j // {replicas} (evaluation-set index '
                         f'problem_ids[j]), replica j % {replicas}; the replicas of a problem share a '
                         'batch and differ only through the global RNG stream (their z and decode noise)')}),
    **({} if probe_settings is None else {'training_settings': probe_settings}),
    **({} if probe_train is None else {'probe_train': probe_train.meta()}),
    **({} if probe_time is None else {'probe_time': probe_time.meta()}),
    **({} if study_meta is None else {'settled_wrong_detection': study_meta}),
    'steps': steps, 'temperature': temperature, 'batch_size': batch_size,
    'seed': int(config.seed), 'topk': topk, 'metrics': args.metrics,
    'context_length': ctx, 'vocab_size': vocab,
    'eos_id': tokenizer.eos_token_id, 'pad_id': tokenizer.pad_token_id,
    'bos_id': tokenizer.bos_token_id,
    'decoder_final': config.sampler.noise_removal, 'ema': not config.eval.disable_ema,
    'state_update': args.state_update, 'state_update_formula': update_formula,
    'state_update_ratio': (None if update_fn is None else
                           [round(times[k + 1] / times[k], 8) for k in range(steps - 1)]),
    'init': args.init, 'init_formula': init_formula, 'init_stats': init_stats,
    'time': args.time, 'time_formula': time_formula,
    'time_lab_passes': time_lab_passes,   # passes 1..M on the lab grid of an M-step run (N for lab)
    'time_value': time_value,             # t of every later pass; null for lab
    'step0': {
      'what': ('step 0 = the input c_N = q_0 E of the first pass, as weights q_0 over the vocabulary '
               'at every generated slot, recorded like a step: step0.npz and decodes_step0.jsonl'),
      'q0': ('one-hot on the random tokens z (c_N = E(z))' if init_fn is None
             else f'the initial weights of --init {args.init}: {init_formula}'),
      'sample_decode': ('z itself: q_0 is one-hot' if init_fn is None else
                        'y ~ q_0 by Gumbel-max, noise from a private generator seeded 3_000_003 + seed'),
      'accuracy_sample': float(correct0['sample'].mean()),
      'accuracy_argmax': float(correct0['argmax'].mean()),
      'entropy_nats_mean': round(float(entropy0[gen_mask].mean()), 4),
      'tv_step1_mean': round(float(tv_step1[gen_mask].mean()), 4),
      'scoring': {k: v for k, v in meta0.items() if k in STEP0_SCORING_KEYS},
    },
    'state_check': {
      'max_rel_dev': max(state_dev), 'passes': len(state_dev),
      'what': ('per pass, max |input of the first transformer block - intended state| / '
               'max |intended state|; the intended state is c_N at the first pass (E(z), or '
               'the --init state recomputed in float64 from its weights), then the update '
               'recomputed in float64 from the previous pass\'s actual input and the lab\'s '
               'carry p_hat E'),
    },
    'nfe_per_batch': nfe, 'peak_gpu_gib': round(peak_gib, 2),
    **extra_meta,
    'scoring': task.scoring,
    'accuracy_final': float(correct['sample'][:, -1].mean()),
    'accuracy_per_step_sample': [round(float(a), 4) for a in acc_sample],
    'accuracy_per_step_argmax': [round(float(a), 4) for a in acc_argmax],
    'versions': {'python': sys.version.split()[0], 'torch': torch.__version__,
                 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)},
    'machine': {'host': os.uname().nodename, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')},
    'git': {'repo': git_head(ROOT), 'github/law': git_head(LAB),
            # A direct Hugging Face download (models.toml's hf table) has no submodule: key it by its repo.
            **({ckpt_source.get('submodule', ckpt_source['repo']): ckpt_source['revision']} if ckpt_source else {})},
    'conventions': {**CONVENTIONS, **task.conventions},
    'files': files_doc,
  }
  write_meta(out, meta)
  print(f'[record] step 0 (the input): {int(correct0["sample"].sum())}/{n} correct (eta_raw), '
        f'{int(correct0["argmax"].sum())}/{n} (argmax); mean entropy '
        f'{meta["step0"]["entropy_nats_mean"]:.3f} nats, mean TV to step 1 {meta["step0"]["tv_step1_mean"]:.3f}')
  print(f'[record] final accuracy (eta_raw, last step): {int(correct["sample"][:, -1].sum())}/{n}')
  print('[record] accuracy per step, eta_raw: ' + ' '.join(f'{a:.2f}' for a in acc_sample))
  print('[record] accuracy per step, argmax : ' + ' '.join(f'{a:.2f}' for a in acc_argmax))
  sizes = {p.name: f'{p.stat().st_size / 1e6:.1f} MB' for p in sorted(out.iterdir())}
  print(f'[record] wrote {out}: {sizes}')
  print(f'[record] done in {(end - start).total_seconds():.0f} s')
  print('[record] to view it: .venv/bin/python scripts/'
        'build_dashboard.py, then open dashboard/index.html')


if __name__ == '__main__':
  main()
