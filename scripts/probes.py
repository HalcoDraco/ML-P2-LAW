#!/usr/bin/env python
"""Training-side probes of scripts/record_trajectories.py: --probe-train (E1) and --probe-time (E2)
of experiments_pablo/config_sweep/PLAN.md (§3, §4). Definitions: NOTATION.md §5, "Probes of the
training distribution"; arrays: AGENT_DOCUMENTATION.md §5.2. Not a script: the recorder imports it.

Both probes run extra passes of f_theta through the lab's own LoopDiT.forward_law between two
passes of the sampler, while the recorder pauses its hooks. They read the sampler's state and
never write it, and they draw no random numbers from torch (their noise comes from numpy
generators of their own), so the sampler's trajectory, decodes and RNG streams are those of a
run without probes. They use the sampler's numerics: bf16 logits g(h) under the backbone's
autocast, divided by T in bf16 (apply_temperature), and metrics in float64 from those logits,
like the recorder's; pair distances and change measures in float32.

Training's corruption (both probes). The lab's UniformState.q_xt under the log-linear schedule:
  z^l = x^l with probability alpha_t = eps + (1 - eps)(1 - t), else v^l ~ Uniform(V), at every
  generated slot; the prompt stays clean. Draw r (1, 2, ...) of a problem fixes u^l ~ U(0, 1) and
  v^l once per slot, from numpy.random.default_rng([20261129, task code, seed, dataset index, r])
  (u for all slots, then v), and sets z_t^l = v^l where u^l < (1 - eps) t, else x^l: the lab's
  test rand < 1 - alpha_t with the same rand at every t. So each draw is a monotone path in t,
  runs that differ only in N or T share their draws, and the seed changes them.

E1, --probe-train D. At each probed pass k + 1 (time tau_k, input c_k), D training first passes
  at the same time, one per draw: p_tr = softmax(g(f_theta(E(z_tau_k), tau_k)) / T), through
  forward_law with no carry, at the sampler's own sigma(tau_k) and temperature T (T_c = T, so that
  only the input differs). Per probed pass, problem and slot it stores the distances between the
  outputs of the pairs of pair_list() (sampler replica x training draw, training x training,
  replica x replica): sqrt(JS) and TV of p_hat, the distance of the states p_hat E over D_E, and
  the distance of the directions of h; and each training output's top-1/top-2 tokens and
  log-probabilities, entropy at T, 1/rho and rho, and softness.
E2, --probe-time. Fixed inputs u, each given at every time t' of TIMES plus its own time, one
  pass f_theta(u, t') each: tokens Z(s) = E(z_s); training states C_tr(s), the expected embedding
  of a first pass on Z(s) at time s; the sampler's states C(k) = c_k; and those as tokens,
  H(k) = E(argmax). Per input, t', problem and slot it stores the output's top-1 token, its
  entropy, how far it moved from the input (JS to the input's weights, distance of the states
  over D_E), and for small vocabularies all of log p_hat'.
"""
import math

import numpy as np

NOISE_SEED = 20261129
TASK_CODES = {'gsm8k': 0, 'sudoku': 1, 'maze': 2}   # the "task code" of the noise draws
FIRST_PASSES = 8          # E1 probes every pass k <= 8 ...
PASS_GRID = 32            # ... every (N/32)-th pass, and the last
S_LEVELS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.0)                         # E2 corruption levels
TIMES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.03, 0.001)      # E2 times t'
KINDS = ('Z', 'Ctr', 'C', 'H')


# ============================================================================== shared
def training_settings(ckpt):
  """How the checkpoint was trained, from its own hyper_parameters (the composed config.yaml of a
  recording shows the lab script's sampling defaults instead; AGENT_DOCUMENTATION.md §5.2)."""
  import torch
  ck = torch.load(str(ckpt), map_location='cpu', mmap=True, weights_only=False)
  cfg = ck['hyper_parameters']['config']
  del ck
  algo, reg = cfg.algo, cfg.algo.carry_regularization
  probs = [float(v) for v in algo.pass_count_probabilities]
  enabled = bool(reg.temperature.enabled)
  rho = float(reg.temperature.range_scale)
  return {
    'source': "the checkpoint's hyper_parameters['config']",
    'pass_count_probabilities': probs,
    'p_two_passes': probs[1] / sum(probs) if len(probs) > 1 else 0.0,
    'delta': float(algo.dt),
    'advance_time_between_passes': bool(algo.advance_time_between_passes),
    'stop_gradient_between_passes': bool(algo.stop_gradient_between_passes),
    'pass_objective': str(algo.pass_objective), 'loss': str(algo.loss),
    'temperature_regularization': enabled, 'range_scale': rho,
    'rho': rho if enabled else 1.0,   # T_c in [1/rho, rho]; 1 when the regularization is off
    'resample_per_pass': bool(reg.temperature.resample_per_pass),
    'gaussian_std': float(reg.gaussian_std), 'rotation_fraction': float(reg.rotation_fraction),
    'noise': {'type': str(cfg.noise.type), 'eps': float(cfg.noise.eps),
              'adaptive': bool(cfg.noise.get('adaptive', False))},
    'sampling_eps': float(cfg.training.sampling_eps),
    'antithetic_sampling': bool(cfg.training.get('antithetic_sampling', False)),
    'time_conditioning': bool(algo.get('time_conditioning', True)),
    'mode_embedding': bool(cfg.model.get('mode_embedding', False)),
  }


def check_settings(settings):
  """The probes emulate the uniform forward process with the log-linear schedule only."""
  noise = settings['noise']
  if noise['type'] != 'log-linear' or noise['adaptive']:
    raise SystemExit(f"probes: the checkpoint was trained with noise {noise}; only the non-adaptive "
                     'log-linear schedule is emulated')
  if settings['mode_embedding']:
    raise SystemExit('probes: the checkpoint has model.mode_embedding, which the probes do not set')


class NoiseDraws:
  """Training's corruption of the answer, with common random numbers (module docstring)."""

  def __init__(self, task_name, seed, vocab, eps):
    if task_name not in TASK_CODES:
      raise SystemExit(f'probes: no noise code for task {task_name!r}')
    self.code, self.seed, self.vocab, self.eps = TASK_CODES[task_name], int(seed), int(vocab), float(eps)

  def draw(self, dataset_index, r, slots):
    """u (slots,) float64 in [0, 1) and v (slots,) int64 in [0, |V|) of draw r (1, 2, ...)."""
    rng = np.random.default_rng([NOISE_SEED, self.code, self.seed, int(dataset_index), int(r)])
    u = rng.random(slots)
    v = rng.integers(0, self.vocab, slots)
    return u, v

  def tokens(self, x, u, v, t):
    """z_t: v where u < 1 - alpha_t = (1 - eps) t, x elsewhere."""
    return np.where(u < (1.0 - self.eps) * float(t), v, x)

  def formula(self):
    return (f'z_t = v where u < (1 - eps) t (eps = {self.eps:g}), else x; u ~ U(0,1) then v ~ '
            f'Uniform(0..{self.vocab - 1}) per generated slot, from numpy.random.default_rng('
            f'[{NOISE_SEED}, {self.code}, {self.seed}, dataset index, r]), r = draw number 1, 2, ...')


def embedding_scale(e64):
  """D_E = (mean over ordered pairs u != v of ||E_u - E_v||^2)^(1/2), so 1 means about one token."""
  vocab = e64.shape[0]
  s1 = (e64 * e64).sum()
  s = e64.sum(0)
  return float(((2 * vocab * s1 - 2 * (s * s).sum()) / (vocab * (vocab - 1))).sqrt())


def sampler_sigma(model_, t, rows):
  """sigma(t) for `rows` rows, computed as LAWSampler.step does: t (a 0-d float32 tensor of the
  grid, or a float) times ones of the model's dtype, then noise -> _sigma_from_alphat ->
  _process_sigma."""
  import torch
  ones = torch.ones(rows, 1, dtype=model_.dtype, device=model_.device)
  if not torch.is_tensor(t):
    t = torch.tensor(float(t), dtype=model_.dtype, device=model_.device)
  t_rows = t * ones
  alpha_t = model_.noise(t_rows)[1]
  return model_._process_sigma(model_._sigma_from_alphat(alpha_t)), t_rows


def schedule_sigma_dev(model_, t_rows, sigma):
  """max |sigma - _pass_schedule's sigma of a one-pass training update at t|: training's first
  pass of a one-pass update runs at t itself (no time offset)."""
  sigmas = model_._pass_schedule(t_rows[:, 0], 1)[0]
  return float((sigmas[0] - sigma).abs().max())


class Capture:
  """The logits g(h) and the hidden state h (the LM head's input) of the forwards run inside it,
  through temporary hooks on backbone.output_layer."""

  def __init__(self, backbone):
    self.layer = backbone.output_layer

  def __enter__(self):
    self.logits, self.hidden = [], []
    self._pre = self.layer.register_forward_pre_hook(lambda m, inputs: self.hidden.append(inputs[0]))
    self._post = self.layer.register_forward_hook(lambda m, inputs, output: self.logits.append(output))
    return self

  def __exit__(self, *exc):
    self._pre.remove()
    self._post.remove()
    return False


def run_pass(model_, xt, valid, sigma, carry, temperature):
  """One pass of the lab's forward_law at temperature T for the prediction and the state, with
  no regularization. Returns the bf16 logits, h and the lab's next state (_build_carry: p_hat E
  at T, prompt slots reset to their clean embeddings)."""
  from models.dit_loop import LAWTrajectory
  trajectory = LAWTrajectory(xt, valid, False, None, carry)
  with Capture(model_.backbone) as cap:
    _, out = model_.backbone.forward_law(trajectory, sigma, prediction_grad=False, return_carry=True,
                                         carry_temperature=temperature, temperature=temperature)
  if len(cap.logits) != 1 or len(cap.hidden) != 1:
    raise SystemExit(f'probe pass: expected one LM-head call, saw {len(cap.logits)}')
  return cap.logits[0], cap.hidden[0], out.carry


def top1(logp):
  """The top token per slot, as the recorder's top1_id (topk, which may break ties unlike argmax)."""
  return logp.topk(1, dim=-1).indices[:, 0]


def log_probs(logits, temperature):
  """log p_hat in float64 from bf16 logits, as the recorder: g(h)/T in bf16, then log_softmax."""
  import torch
  from models.dit_loop import apply_temperature
  return torch.log_softmax(apply_temperature(logits, temperature).double(), dim=-1)


def entropy(logp):
  return -(logp.exp() * logp).sum(-1)


def pair_list(replicas, draws):
  """The pairs of outputs compared at a probed pass, as (a, b, kind): cross (sampler replica a,
  training draw r), within training (r < r'), within the sampler (a < a'). Labels s<a>, tr<r>,
  0-based: tr0 is draw 1 of the noise seed."""
  pairs = [(f's{a}', f'tr{r}', 'cross') for a in range(replicas) for r in range(draws)]
  pairs += [(f'tr{r}', f'tr{q}', 'train') for r in range(draws) for q in range(r + 1, draws)]
  pairs += [(f's{a}', f's{b}', 'sampler') for a in range(replicas) for b in range(a + 1, replicas)]
  return pairs


def pair_distances(js_tv, a, b, d_e):
  """Per-slot distances between two outputs a and b at the same t, problem and slot; each is a
  dict with logp (slots, |V|) float32, state c = p_hat E (slots, d) float32 and hn = h/||h||
  (slots, d) float32. Returns sqrt(JS) (JS in nats), TV, ||c_a - c_b|| / D_E, ||hn_a - hn_b||."""
  js, tv = js_tv(a['logp'], b['logp'])
  return (js.clamp_min(0).sqrt(), tv, (a['c'] - b['c']).norm(dim=-1) / d_e,
          (a['hn'] - b['hn']).norm(dim=-1))


def output_side(logp64, hidden, e64, d_e):
  """What a pair distance needs from one output, plus its softness ||p_hat E - E_top1|| / D_E."""
  c64 = logp64.exp() @ e64
  softness = (c64 - e64[top1(logp64)]).norm(dim=-1) / d_e
  side = {'logp': logp64.float(), 'c': c64.float()}
  if hidden is not None:
    h = hidden.float()
    side['hn'] = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-30)
  return side, softness, c64


def probed_passes(steps):
  """E1's probed passes, as 0-based pass indices k (pass k + 1, at tau_k, on c_k): every k <= 8,
  every (N/32)-th pass (the 32 times of linspace(1, 1e-5, 33) when 32 divides N, a grid that
  nests across N), and the last."""
  stride = max(1, steps // PASS_GRID)
  ks = set(range(min(FIRST_PASSES, steps - 1) + 1)) | set(range(0, steps, stride)) | {steps - 1}
  return sorted(ks)


def time_probe_levels(steps):
  """E2's sampler states C(k), k passes done: {1, 2, 3, 5, 10, N/4, N/2, N - 1} within 1..N-1
  (N = 128: 1, 2, 3, 5, 10, 32, 64, 127)."""
  return sorted({k for k in (1, 2, 3, 5, 10, steps // 4, steps // 2, steps - 1) if 1 <= k <= steps - 1})


# ============================================================================== E1
class TrainProbe:
  """--probe-train: training first passes beside the sampler's passes (module docstring, E1)."""

  def __init__(self, model_, task_name, seed, draws, replicas, temperature, settings, steps, n_problems,
               slots, full_p, js_tv):
    self.model, self.D, self.R, self.T = model_, int(draws), int(replicas), float(temperature)
    self.settings, self.full_p, self.js_tv = settings, full_p, js_tv
    self.rho = settings['rho']
    self.noise = NoiseDraws(task_name, seed, model_.vocab_size, settings['noise']['eps'])
    self.passes = probed_passes(steps)
    self.index = {k: j for j, k in enumerate(self.passes)}
    e = model_.backbone.vocab_embed.matrix.detach()
    self.e64 = e.double()
    self.embed = e.float().cpu().numpy()
    self.d_e = embedding_scale(self.e64)
    self.pairs = pair_list(self.R, self.D)
    self.sigma_dev = 0.0      # probe sigma vs _pass_schedule's
    self.carry_dev = 0.0      # p_hat E in float64 vs the lab's _build_carry, relative
    self.seconds = 0.0
    n, m, V = len(self.passes), len(self.pairs), model_.vocab_size
    P, D, R, J = n_problems, self.D, self.R, slots
    nan = lambda *shape: np.full(shape, np.nan, dtype=np.float32)
    neg = lambda *shape: np.full(shape, -1, dtype=np.int32)
    self.a = {
      'pass_index': np.array(self.passes, dtype=np.int32), 't': np.full(n, np.nan),
      'sigma': np.full(n, np.nan, dtype=np.float32),
      'problem': np.arange(P, dtype=np.int32), 'dataset_index': neg(P), 'answer': neg(P, J),
      'pair_a': np.array([p[0] for p in self.pairs]), 'pair_b': np.array([p[1] for p in self.pairs]),
      'pair_kind': np.array([p[2] for p in self.pairs]),
      'd_js': nan(n, P, m, J), 'd_tv': nan(n, P, m, J), 'd_c': nan(n, P, m, J), 'd_h': nan(n, P, m, J),
      'tr_input_id': neg(n, P, D, J), 'tr_top1_id': neg(n, P, D, J), 'tr_top2_id': neg(n, P, D, J),
      'tr_top1_logp': nan(n, P, D, J), 'tr_top2_logp': nan(n, P, D, J),
      'tr_entropy': nan(n, P, D, J), 'tr_entropy_lo': nan(n, P, D, J), 'tr_entropy_hi': nan(n, P, D, J),
      'tr_softness': nan(n, P, D, J), 's_softness': nan(n, P, R, J),
      'd_e': np.float64(self.d_e),
    }
    if full_p:
      self.a['tr_logp'] = nan(n, P, D, J, V)
      self.a['embed'] = self.embed

  def begin_batch(self, b0, rows, xt, valid, prompt_len, gen_len, answer_of, index_of):
    """A batch of rows b0 .. b0 + rows - 1 of the recording: whole problems, each in R consecutive
    rows. answer_of(row) -> x at the generated slots (np int64); index_of(row) -> dataset index."""
    import torch
    if b0 % self.R or rows % self.R:
      raise SystemExit('probe-train: a batch must hold whole problems (batch size a multiple of --replicas)')
    self.b0, self.rows = b0, rows
    self.problems = [(b0 + bi) // self.R for bi in range(0, rows, self.R)]
    self.draws = []       # per (problem of the batch, draw): (row in the training batch, x, u, v, p0, g)
    lead = []
    for pb, p in enumerate(self.problems):
      row = p * self.R
      p0, g = int(prompt_len[row]), int(gen_len[row])
      x = answer_of(row)
      if len(x) != g:
        raise SystemExit(f'probe-train: answer of {len(x)} tokens for {g} generated slots')
      self.a['dataset_index'][p] = index_of(row)
      self.a['answer'][p, :g] = x
      for r in range(self.D):
        u, v = self.noise.draw(index_of(row), r + 1, g)
        self.draws.append((pb * self.D + r, x, u, v, p0, g))
        lead.append(pb * self.R)      # the batch row of replica 0, for the prompt
    lead = torch.tensor(lead, device=xt.device)
    self.xt = xt[lead].clone()        # the prompt as the sampler holds it; generated slots set per pass
    self.valid = None if valid is None else valid[lead].clone()

  def probe(self, k, t, logits_s, hidden_s):
    """Probed pass k + 1 at time t = state.timesteps[k] (0-d tensor): the sampler's logits and h
    of that pass, (rows, context, |V|) and (rows, context, d), and the training passes."""
    import time
    import torch
    torch.cuda.synchronize()
    tick = time.perf_counter()
    j = self.index[k]
    t_float = float(t)
    for row, x, u, v, p0, g in self.draws:
      z = self.noise.tokens(x, u, v, t_float)
      self.xt[row, p0:p0 + g] = torch.as_tensor(z, device=self.xt.device)
    sigma, t_rows = sampler_sigma(self.model, t, self.xt.shape[0])
    self.sigma_dev = max(self.sigma_dev, schedule_sigma_dev(self.model, t_rows, sigma))
    logits_tr, hidden_tr, carry_tr = run_pass(self.model, self.xt, self.valid, sigma, None, self.T)
    self.a['t'][j] = t_float
    self.a['sigma'][j] = float(sigma[0])
    for pb, p in enumerate(self.problems):
      sides = {}
      for a in range(self.R):
        bi = pb * self.R + a
        p0, g = self._span(pb)
        lp = log_probs(logits_s[bi, p0:p0 + g], self.T)
        side, soft, _ = output_side(lp, hidden_s[bi, p0:p0 + g], self.e64, self.d_e)
        self.a['s_softness'][j, p, a, :g] = soft.cpu().numpy()
        sides[f's{a}'] = side
      for r in range(self.D):
        row, x, u, v, p0, g = self.draws[pb * self.D + r]
        lg = logits_tr[row, p0:p0 + g]
        lp = log_probs(lg, self.T)
        side, soft, c64 = output_side(lp, hidden_tr[row, p0:p0 + g], self.e64, self.d_e)
        lab = carry_tr[row, p0:p0 + g].double()
        self.carry_dev = max(self.carry_dev, float((lab - c64).abs().max() / c64.abs().max()))
        top_lp, top_id = lp.topk(2, dim=-1)
        put = lambda name, value: self.a[name].__setitem__((j, p, r, slice(0, g)), value)
        put('tr_input_id', self.xt[row, p0:p0 + g].int().cpu().numpy())
        put('tr_top1_id', top_id[:, 0].int().cpu().numpy())
        put('tr_top2_id', top_id[:, 1].int().cpu().numpy())
        put('tr_top1_logp', top_lp[:, 0].float().cpu().numpy())
        put('tr_top2_logp', top_lp[:, 1].float().cpu().numpy())
        put('tr_entropy', entropy(lp).float().cpu().numpy())
        put('tr_entropy_lo', entropy(log_probs(lg, 1.0 / self.rho)).float().cpu().numpy())
        put('tr_entropy_hi', entropy(log_probs(lg, self.rho)).float().cpu().numpy())
        put('tr_softness', soft.float().cpu().numpy())
        if self.full_p:
          self.a['tr_logp'][j, p, r, :g] = lp.float().cpu().numpy()
        sides[f'tr{r}'] = side
      g = self._span(pb)[1]
      for m, (name_a, name_b, _) in enumerate(self.pairs):
        d_js, d_tv, d_c, d_h = pair_distances(self.js_tv, sides[name_a], sides[name_b], self.d_e)
        for key, value in (('d_js', d_js), ('d_tv', d_tv), ('d_c', d_c), ('d_h', d_h)):
          self.a[key][j, p, m, :g] = value.float().cpu().numpy()
    del logits_tr, hidden_tr, carry_tr
    torch.cuda.synchronize()
    self.seconds += time.perf_counter() - tick

  def _span(self, pb):
    row, x, u, v, p0, g = self.draws[pb * self.D]
    return p0, g

  def meta(self):
    return {
      'what': ('E1 (experiments_pablo/config_sweep/PLAN.md §3): at each probed pass k + 1 (time tau_k), '
               f'{self.D} training first passes p_tr = softmax(g(f_theta(E(z_tau_k), tau_k)) / T) on the '
               'answer corrupted by the uniform forward process, through forward_law with no carry, at '
               "the sampler's sigma(tau_k) and T_c = T; pair distances to the sampler's outputs of the same "
               'pass and between draws and replicas, and the training outputs\' marginals (probe_train.npz)'),
      'draws': self.D, 'replicas': self.R, 'noise': self.noise.formula(),
      'probed_passes': self.passes, 'pairs': [list(p) for p in self.pairs],
      'temperature': self.T, 'rho': self.rho, 'd_e': self.d_e,
      'sigma_check': {'max_abs_dev': self.sigma_dev,
                      'what': "max |probe sigma - _pass_schedule(t, 1)'s sigma| over the probed passes"},
      'carry_check': {'max_rel_dev': self.carry_dev,
                      'what': ("max |lab's _build_carry state - p_hat E in float64| / max |p_hat E| at the "
                               "generated slots of the training passes; bf16 rounding of the lab's softmax")},
      'seconds': round(self.seconds, 1),
    }


# ============================================================================== E2
class TimeProbe:
  """--probe-time: fixed inputs given at every time t' (module docstring, E2)."""

  def __init__(self, model_, task_name, seed, temperature, settings, steps, n_problems, slots, full_p, js_tv):
    self.model, self.T, self.settings, self.full_p, self.js_tv = model_, float(temperature), settings, full_p, js_tv
    self.noise = NoiseDraws(task_name, seed, model_.vocab_size, settings['noise']['eps'])
    self.delta, self.eps_s = settings['delta'], settings['sampling_eps']
    self.ks = time_probe_levels(steps)
    self.inputs = ([('Z', s) for s in S_LEVELS] + [('Ctr', s) for s in S_LEVELS]
                   + [('C', k) for k in self.ks] + [('H', k) for k in self.ks])
    self.slot = {key: i for i, key in enumerate(self.inputs)}
    e = model_.backbone.vocab_embed.matrix.detach()
    self.e64, self.e32 = e.double(), e.float()
    self.d_e = embedding_scale(self.e64)
    self.own_checks = []      # C(k) at t' = tau_k against the sampler's own pass k + 1
    self.pending = {}         # k -> logits of C(k) at tau_k, until the sampler's pass k + 1
    self.seconds = 0.0
    n_in, n_t, V, P, J = len(self.inputs), len(TIMES) + 1, model_.vocab_size, n_problems, slots
    nan = lambda *shape: np.full(shape, np.nan, dtype=np.float32)
    neg = lambda *shape: np.full(shape, -1, dtype=np.int32)
    self.a = {
      'kind': np.array([kind for kind, _ in self.inputs]),
      'level': np.array([float(level) for _, level in self.inputs]),
      'own_time': np.full(n_in, np.nan), 'build_time': np.full(n_in, np.nan),
      't_prime': np.full((n_in, n_t), np.nan), 'sigma': np.full((n_in, n_t), np.nan, dtype=np.float32),
      'problem': np.arange(P, dtype=np.int32), 'dataset_index': neg(P), 'answer': neg(P, J),
      'input_id': neg(n_in, P, J),
      'out_top1': neg(n_in, n_t, P, J), 'out_entropy': nan(n_in, n_t, P, J),
      'change_js': nan(n_in, n_t, P, J), 'change_vec': nan(n_in, n_t, P, J),
      'd_e': np.float64(self.d_e),
    }
    if full_p:
      self.a['input_logq'] = nan(n_in, P, J, V)
      self.a['out_logp'] = nan(n_in, n_t, P, J, V)
    for i, (kind, level) in enumerate(self.inputs):   # own times known before the run
      if kind == 'Z':
        self.a['own_time'][i] = level if level > 0 else self.eps_s
      elif kind == 'Ctr':
        build = max(level, self.delta + self.eps_s * (1 - self.delta))
        self.a['build_time'][i] = build
        self.a['own_time'][i] = build - self.delta

  # -- inputs of a batch
  def begin_batch(self, b0, rows, xt, valid, prompt_len, gen_len, answer_of, index_of):
    """Z(s) and C_tr(s) of the batch's problems (draw 1), given at every t'."""
    import time
    import torch
    torch.cuda.synchronize()
    tick = time.perf_counter()
    self.b0, self.rows, self.xt, self.valid = b0, rows, xt, valid
    self.span = [(int(prompt_len[b0 + bi]), int(gen_len[b0 + bi])) for bi in range(rows)]
    xs, us, vs = [], [], []
    for bi in range(rows):
      p0, g = self.span[bi]
      x = answer_of(b0 + bi)
      if len(x) != g:
        raise SystemExit(f'probe-time: answer of {len(x)} tokens for {g} generated slots')
      self.a['dataset_index'][b0 + bi] = index_of(b0 + bi)
      self.a['answer'][b0 + bi, :g] = x
      u, v = self.noise.draw(index_of(b0 + bi), 1, g)
      xs.append(x), us.append(u), vs.append(v)
    for s in S_LEVELS:
      xt_s = xt.clone()
      for bi in range(rows):
        p0, g = self.span[bi]
        xt_s[bi, p0:p0 + g] = torch.as_tensor(self.noise.tokens(xs[bi], us[bi], vs[bi], s), device=xt.device)
      onehot = self._onehot(xt_s)
      i = self.slot[('Z', s)]
      self._respond(i, xt_s, None, onehot, self.e32[xt_s], float(self.a['own_time'][i]))
      i = self.slot[('Ctr', s)]
      sigma, _ = sampler_sigma(self.model, float(self.a['build_time'][i]), rows)
      logits, _, carry = run_pass(self.model, xt_s, valid, sigma, None, self.T)
      logq = [log_probs(logits[bi, p0:p0 + g], self.T) for bi, (p0, g) in enumerate(self.span)]
      self._respond(i, xt_s, carry, logq, carry, float(self.a['own_time'][i]))
      del logits, carry
    torch.cuda.synchronize()
    self.seconds += time.perf_counter() - tick

  def _onehot(self, xt):
    import torch
    out = []
    for bi, (p0, g) in enumerate(self.span):
      logq = torch.full((g, self.model.vocab_size), -math.inf, dtype=torch.float64, device=xt.device)
      logq.scatter_(-1, xt[bi, p0:p0 + g, None], 0.0)
      out.append(logq)
    return out

  # -- the sampler's states
  def after_pass(self, k, logits, state):
    """After the sampler's pass k + 1 (0-based index k), with its logits: check C(k) at tau_k
    against this pass if it was probed, then probe C(k + 1) and H(k + 1) if k + 1 is a level."""
    import time
    import torch
    torch.cuda.synchronize()
    tick = time.perf_counter()
    if k in self.pending:
      mine = self.pending.pop(k)
      same = bool(torch.equal(mine, logits))
      dev = 0.0 if same else float((mine.float() - logits.float()).abs().max())
      self.own_checks.append({'k': k, 'bit_identical': same, 'max_abs_dev': dev})
    level = k + 1
    if level in self.ks and not state.done:
      t_own = state.timesteps[level]                       # pass level + 1 runs at tau_level on c_level
      logq = [log_probs(logits[bi, p0:p0 + g], self.T) for bi, (p0, g) in enumerate(self.span)]
      c = state.trajectory.carry
      i = self.slot[('C', level)]
      self.a['own_time'][i] = float(t_own)
      self.pending[level] = self._respond(i, state.trajectory.xt, c, logq, c, t_own, keep_own=True)
      xt_h = state.trajectory.xt.clone()
      for bi, (p0, g) in enumerate(self.span):
        xt_h[bi, p0:p0 + g] = top1(logq[bi])
      i = self.slot[('H', level)]
      self.a['own_time'][i] = float(t_own)
      self._respond(i, xt_h, None, self._onehot(xt_h), self.e32[xt_h], t_own)
    torch.cuda.synchronize()
    self.seconds += time.perf_counter() - tick

  def _respond(self, i, xt, carry, logq, u_vec, t_own, keep_own=False):
    """Input i (tokens xt with no carry, or the carry), with weights logq per batch row
    ((g, |V|) float64) and vectors u_vec (rows, context, d), given at every t' of TIMES and at
    t_own: one pass each, the outputs' measures stored. Returns the logits at t_own if keep_own."""
    import torch
    rows = self.rows
    own = None
    for bi, (p0, g) in enumerate(self.span):
      row = self.b0 + bi
      self.a['input_id'][i, row, :g] = top1(logq[bi]).int().cpu().numpy()
      if self.full_p:
        self.a['input_logq'][i, row, :g] = logq[bi].float().cpu().numpy()
    for ti, t_prime in enumerate(TIMES + (t_own,)):
      sigma, _ = sampler_sigma(self.model, t_prime, rows)
      logits, _, _ = run_pass(self.model, xt, self.valid, sigma, carry, self.T)
      self.a['t_prime'][i, ti] = float(t_prime)
      self.a['sigma'][i, ti] = float(sigma[0])
      for bi, (p0, g) in enumerate(self.span):
        row = self.b0 + bi
        lp = log_probs(logits[bi, p0:p0 + g], self.T)
        js, _ = self.js_tv(lp.float(), logq[bi].float())
        moved = ((lp.exp() @ self.e64).float() - u_vec[bi, p0:p0 + g].float()).norm(dim=-1) / self.d_e
        self.a['out_top1'][i, ti, row, :g] = top1(lp).int().cpu().numpy()
        self.a['out_entropy'][i, ti, row, :g] = entropy(lp).float().cpu().numpy()
        self.a['change_js'][i, ti, row, :g] = js.float().cpu().numpy()
        self.a['change_vec'][i, ti, row, :g] = moved.cpu().numpy()
        if self.full_p:
          self.a['out_logp'][i, ti, row, :g] = lp.float().cpu().numpy()
      if keep_own and ti == len(TIMES):
        own = logits.clone()
      del logits
    return own

  def meta(self):
    checks = self.own_checks
    return {
      'what': ("E2 (experiments_pablo/config_sweep/PLAN.md §4): fixed inputs given at every time t', one "
               "pass f_theta(u, t') each, through forward_law at temperature T (probe_time.npz)"),
      'inputs': {'Z': 'E(z_s), tokens of draw 1 corrupted at s; own time s (0.001 for s = 0, z_0 = x)',
                 'Ctr': ("softmax(g(f_theta(E(z_s), s_b)) / T) E, the lab's _build_carry, with "
                         's_b = max(s, delta + sampling_eps (1 - delta)); own time s_b - delta'),
                 'C': "c_k, the sampler's state after k passes (the input of pass k + 1); own time tau_k",
                 'H': 'E(argmax p_hat_k), the argmax of c_k as tokens; own time tau_k'},
      's_levels': list(S_LEVELS), 'k_levels': self.ks, 'times': list(TIMES),
      'times_note': "t_prime[i] = TIMES then input i's own time (a duplicate for Z, whose own times are in TIMES)",
      'noise': self.noise.formula(), 'delta': self.delta, 'sampling_eps': self.eps_s,
      'temperature': self.T, 'd_e': self.d_e,
      'own_time_check': {
        'what': "logits of C(k) at t' = tau_k against the sampler's own pass k + 1: bit-identical?",
        'all_bit_identical': all(c['bit_identical'] for c in checks) if checks else None,
        'checks': checks},
      'seconds': round(self.seconds, 1),
    }


# ============================================================================== file layout
# Shapes: n probed passes (E1) or inputs (E2), P problems, m pairs, D draws, R replicas, J slots,
# |V| tokens, n_t times. Slot j is generated position prompt_len + j, as in metrics.npz.
FILES_DOC = {
  'probe_train.npz': {
    'pass_index, t, sigma': "(n,) the probed passes as 0-based pass indices k (pass k + 1, the sampler's "
                            'input c_k), their time tau_k and the sigma(tau_k) of both sides',
    'problem, dataset_index, answer': '(P,) problem number (rows R p .. R p + R - 1), evaluation-set index; '
                                      '(P, J) the answer x that training corrupts',
    'pair_a, pair_b, pair_kind': "(m,) the outputs of each pair: s<a> = sampler replica a (row R p + a), "
                                 'tr<r> = training draw r + 1; kind cross, train (within training) or '
                                 'sampler (within the sampler)',
    'd_js, d_tv, d_c, d_h': ('(n, P, m, J) per-slot distances of each pair, float32: sqrt(JS) (JS in nats) '
                             'and TV of p_hat at T; ||p_hat_a E - p_hat_b E|| / D_E; ||h_a/|h_a| - '
                             'h_b/|h_b|||, h the input of the LM head'),
    'tr_input_id': '(n, P, D, J) the corrupted tokens z_tau of each draw, the training pass\'s input',
    'tr_top1_id, tr_top2_id, tr_top1_logp, tr_top2_logp': '(n, P, D, J) of the training outputs, at T',
    'tr_entropy, tr_entropy_lo, tr_entropy_hi': '(n, P, D, J) entropy (nats) of the training outputs at '
                                                "T, at T_c = 1/rho and at T_c = rho (training's range)",
    'tr_softness, s_softness': '(n, P, D, J), (n, P, R, J) ||p_hat E - E_top1|| / D_E of the training '
                               "and the sampler's outputs: 0 for a token embedding",
    'tr_logp': '(n, P, D, J, |V|) all of log p_hat of the training outputs, at T (|V| <= 64 only)',
    'embed, d_e': '(|V|, d) the embedding table E (|V| <= 64 only); D_E, the RMS distance between two '
                  'distinct token embeddings',
  },
  'probe_time.npz': {
    'kind, level': "(n,) input kind Z, Ctr, C or H, and its level: s (Z, Ctr) or k (C, H)",
    'own_time, build_time': "(n,) the input's own time; for Ctr the time of the pass that built it",
    't_prime, sigma': "(n, n_t) the times each input was given (meta.json probe_time.times, then its own "
                      'time) and their sigma',
    'problem, dataset_index, answer': '(P,), (P,), (P, J) as in probe_train.npz (one row per problem)',
    'input_id, input_logq': "(n, P, J) the input's top token (its token, for Z and H); (n, P, J, |V|) its "
                            'log-weights q: one-hot for tokens, log p_hat for the soft states (|V| <= 64 only)',
    'out_top1, out_entropy': "(n, n_t, P, J) the output's top token and entropy (nats), at T",
    'change_js, change_vec': '(n, n_t, P, J) JS(p_hat\', q) in nats and ||p_hat\' E - u|| / D_E, u the '
                             'input vector: how far the pass moved its input',
    'out_logp': "(n, n_t, P, J, |V|) all of log p_hat' (|V| <= 64 only)",
    'd_e': 'D_E, as in probe_train.npz',
  },
}
