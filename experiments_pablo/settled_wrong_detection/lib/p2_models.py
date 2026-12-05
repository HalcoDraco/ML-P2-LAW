"""Part 2's model families for the heads (PLAN_P2.md §5.6-5.8): boosted trees, logistic regression and the GRU,
each with log-loss (the imbalance-aware option off) or focal loss (on), and the focal outputs' map back.

Focal loss (§5.7), gamma = 2 and no class weights: for a row of class y with predicted probabilities p,
    l = -(1 - p_y)^gamma ln p_y,
with p = (1 - sigma(z), sigma(z)) for a binary head of logit z, and the softmax for the 3 cases. Every term is
multiplied by the row's weight. Focal outputs are under-confident; before anything uses them they are mapped back to
probabilities, q_k proportional to 1 / |h'(p_k)| with h(p) = -(1 - p)^gamma ln p (Charoenphakdee et al., CVPR 2021),
which is exact for the population minimizer. With gamma = 0 the loss is the log-loss and the map is the identity.

- Trees: LightGBM gradient boosting, learning rate 0.05, 255 bins, no row or column subsampling, best-first leaves.
  Off: LightGBM's own binary or multiclass objective, which starts from the log-odds (log shares) of the weighted
  classes. On: a custom objective with the focal gradient and diagonal hessian in the raw scores, the hessian clipped
  below at 1e-6 times the row weight (the loss is not convex for confidently wrong rows), the 3-case hessian scaled
  by K / (K - 1) as LightGBM's softmax objective does, and the same starting score given as init_score (which a
  LightGBM model does not store: Tree adds it back). With gamma = 0 the custom objective reproduces LightGBM's own.
- Logistic regression: sklearn's parameterization and solver, C sum_i w_i l_i + |beta|^2 / 2 with the intercept
  unpenalized, minimized by SciPy's L-BFGS-B with sklearn's scaling and tolerances (lbfgs, tol 1e-5), binary or
  multinomial (all K classes' coefficients penalized). The inputs are standardized with run weights on the fit's
  rows; the standardized design is never stored: the products fold the standardization into the coefficients and
  run over row chunks in float64, so the full-vector Route A (240,000 x 4,612 on Sudoku) fits in little memory. A
  focal fit starts from the log-loss solution of the same configuration (its objective is not convex).
- GRU: one GRU layer of 4 or 8 units and a linear output at every grid pass, over each run's pass grid (causal,
  state zero at pass 1), on standardized inputs; Adam (learning rate 0.01, weight decay as the option), batches of
  512 whole runs, at most 300 epochs, early stopping with patience 20 on the fit's own loss.
"""

import math

import numpy as np
import scipy.optimize
from scipy.special import log_expit, logsumexp


GAMMA = 2.0
HESSIAN_FLOOR = 1e-6
TREE_LEARNING_RATE = 0.05
MAX_BIN = 255
LOGISTIC_TOL = 1e-5      # part 1's tol (train_heads.fit_linear), sklearn's gtol
LOGISTIC_MAX_ITER = 1000
CHUNK_ROWS = 8192
GRU_LEARNING_RATE = 0.01
GRU_BATCH_RUNS = 512
GRU_MAX_EPOCHS = 300
GRU_PATIENCE = 20
GRU_MIN_DELTA = 1e-4


# Losses and the map back.

def softplus(x):
    return np.logaddexp(0.0, x)


def binary_log_loss(z, y, w):
    """Run-weighted mean log-loss of logits z for labels y."""
    return float(np.average(np.logaddexp(0.0, np.where(y, -z, z)), weights=w))


def multiclass_log_loss(logp, y, w):
    """Run-weighted mean log-loss of log-probabilities logp (row, class) for classes y."""
    return float(np.average(-logp[np.arange(len(y)), y], weights=w))


def log_softmax(Z):
    return Z - logsumexp(Z, axis=1, keepdims=True)


def focal_binary_terms(z, y, gamma=GAMMA, hessian=True):
    """Focal loss of logits z for labels y, with its first and second derivatives in z, per row (no weights)."""
    z = np.asarray(z, dtype=np.float64)
    s = np.where(y, 1.0, -1.0)
    u = s * z                                      # the true class's logit
    log_q, log_r = log_expit(u), log_expit(-u)     # ln q and ln(1 - q), q = p_y
    q, r = np.exp(log_q), np.exp(log_r)
    r_gamma = np.exp(gamma * log_r)
    loss = r_gamma * -log_q
    grad = s * r_gamma * (gamma * q * log_q - r)
    if not hessian:
        return loss, grad
    hess = q * r_gamma * (r * (1 + 2 * gamma + gamma * log_q) - gamma ** 2 * q * log_q)
    return loss, grad, hess


def focal_multiclass_terms(Z, y, gamma=GAMMA, hessian=True):
    """Focal loss of raw scores Z (row, class) for classes y, its gradient and diagonal hessian in Z (no weights)."""
    Z = np.asarray(Z, dtype=np.float64)
    n, K = Z.shape
    logp = log_softmax(Z)
    p = np.exp(logp)
    onehot = np.arange(K)[None, :] == np.asarray(y)[:, None]
    log_py = logp[onehot]
    py = p[onehot]
    r = np.where(onehot, 0.0, p).sum(axis=1)       # 1 - p_y, without cancellation
    loss = np.power(r, gamma) * -log_py
    if gamma == 0:
        D, dD = -np.ones(n), np.zeros(n)
    else:
        # D = h'(p_y) p_y, so that the gradient is D (onehot - p); dD = dD / dp_y.
        D = gamma * py * np.power(r, gamma - 1) * log_py - np.power(r, gamma)
        dD = gamma * np.power(r, gamma - 2) * (r * log_py - (gamma - 1) * py * log_py + 2 * r)
    delta = onehot - p
    grad = D[:, None] * delta
    if not hessian:
        return loss, grad
    hess = dD[:, None] * py[:, None] * delta ** 2 - D[:, None] * p * (1 - p)
    return loss, grad, hess


def _log_softplus(a):
    """ln(ln(1 + e^a)), accurate for very negative a."""
    a = np.asarray(a, dtype=np.float64)
    small = a < -30
    out = np.empty_like(a)
    out[small] = a[small] + np.log1p(-0.5 * np.exp(a[small]))
    out[~small] = np.log(softplus(a[~small]))
    return out


def _log_abs_h_prime(log_p, log_r, gamma):
    """ln|h'(p)| for h(p) = -(1 - p)^gamma ln p, from ln p and ln(1 - p):
    |h'(p)| = (1 - p)^(gamma - 1) [(1 - p) / p - gamma ln p]."""
    if gamma == 0:
        return -log_p
    a = log_r - log_p                               # ln((1 - p) / p); -ln p = softplus(a)
    return (gamma - 1) * log_r + np.logaddexp(a, math.log(gamma) + _log_softplus(a))


def focal_map_binary(z, gamma=GAMMA):
    """The logit of the probability that a focal fit's logit z stands for: ln|h'(p_0)| - ln|h'(p_1)|."""
    z = np.asarray(z, dtype=np.float64)
    log_p1, log_p0 = log_expit(z), log_expit(-z)
    return _log_abs_h_prime(log_p0, log_p1, gamma) - _log_abs_h_prime(log_p1, log_p0, gamma)


def focal_map_multiclass(Z, gamma=GAMMA):
    """The log-probabilities that a focal fit's raw scores Z (row, class) stand for: -ln|h'(p_k)|, normalized."""
    logp = log_softmax(np.asarray(Z, dtype=np.float64))
    K = logp.shape[1]
    log_r = np.stack([logsumexp(np.delete(logp, k, axis=1), axis=1) for k in range(K)], axis=1)
    minus = -_log_abs_h_prime(logp, log_r, gamma)
    return minus - logsumexp(minus, axis=1, keepdims=True)


def calibrated(raw, option, n_classes):
    """Outputs as everything downstream uses them: a binary head's logit, or the 3 cases' log-probabilities."""
    raw = np.asarray(raw, dtype=np.float64)
    if n_classes == 2:
        return focal_map_binary(raw) if option == 'on' else raw
    return focal_map_multiclass(raw) if option == 'on' else log_softmax(raw)


def log_loss_of(outputs, y, w, n_classes):
    """Run-weighted mean log-loss of calibrated outputs."""
    return binary_log_loss(outputs, y, w) if n_classes == 2 else multiclass_log_loss(outputs, y, w)


def start_score(y, w, n_classes):
    """The log-odds (binary) or log shares (3 cases) of the weighted classes, LightGBM's own starting score."""
    if n_classes == 2:
        p = np.average(y, weights=w)
        return np.log(p / (1 - p))
    shares = np.bincount(y, weights=w, minlength=n_classes) / w.sum()
    return np.log(np.maximum(shares, 1e-15))


# Boosted trees (LightGBM).

def tree_params(leaves, min_leaf, l2, n_classes, threads=1):
    params = dict(boosting='gbdt', learning_rate=TREE_LEARNING_RATE, num_leaves=leaves, min_data_in_leaf=min_leaf,
                  lambda_l2=l2, max_depth=-1, min_sum_hessian_in_leaf=1e-3, feature_fraction=1.0,
                  bagging_fraction=1.0, bagging_freq=0, max_bin=MAX_BIN, feature_pre_filter=False,
                  force_col_wise=True, deterministic=True, seed=0, num_threads=threads, verbose=-1, metric='none')
    if n_classes > 2:
        params['num_class'] = n_classes
    return params


def focal_objective(n_classes, gamma=GAMMA):
    """LightGBM's custom objective: the focal gradient and clipped diagonal hessian, times the row weights."""
    factor = n_classes / (n_classes - 1)

    def objective(preds, data):
        y = data.get_label().astype(np.int64)
        w = data.get_weight()
        if n_classes == 2:
            _, grad, hess = focal_binary_terms(preds, y.astype(bool), gamma)
        else:
            _, grad, hess = focal_multiclass_terms(preds, y, gamma)
            hess = hess * factor
            w = w[:, None]
        return grad * w, np.maximum(hess, HESSIAN_FLOOR) * w

    return objective


class Tree:
    """A LightGBM booster and the starting score of its custom objective (zero for LightGBM's own objectives)."""

    def __init__(self, booster, init):
        self.booster = booster
        self.init = init

    def raw(self, X, n_trees):
        return self.booster.predict(X, raw_score=True, num_iteration=n_trees) + self.init


def fit_tree(X, y, w, leaves, min_leaf, l2, n_trees, option, n_classes, threads=1, gamma=GAMMA):
    import lightgbm as lgb

    params = tree_params(leaves, min_leaf, l2, n_classes, threads)
    dataset_params = dict(max_bin=MAX_BIN, feature_pre_filter=False, verbose=-1)
    y = np.asarray(y).astype(np.int64)
    if option == 'off':
        params['objective'] = 'binary' if n_classes == 2 else 'multiclass'
        data = lgb.Dataset(X, label=y, weight=w, params=dataset_params, free_raw_data=True)
        return Tree(lgb.train(params, data, num_boost_round=n_trees), 0.0)
    init = start_score(y, w, n_classes)
    params['objective'] = focal_objective(n_classes, gamma)
    init_score = np.full(len(y), init) if n_classes == 2 else np.tile(init, (len(y), 1))
    data = lgb.Dataset(X, label=y, weight=w, init_score=init_score, params=dataset_params, free_raw_data=True)
    return Tree(lgb.train(params, data, num_boost_round=n_trees), init)


# Logistic regression on implicitly standardized inputs.

class Design:
    """The columns of several row-aligned arrays (blocks), with a run-weighted standardization of chosen rows.

    Products with coefficients run over chunks of rows in float64 and fold the standardization into the
    coefficients, so that no standardized copy of the design is made.
    """

    def __init__(self, blocks):
        self.blocks = [b.reshape(len(b), -1) for b in blocks]
        self.n_rows = len(self.blocks[0])
        self.n_columns = sum(b.shape[1] for b in self.blocks)
        if any(len(b) != self.n_rows for b in self.blocks):
            raise ValueError('design blocks must have the same rows')

    def chunks(self, rows):
        for start in range(0, len(rows), CHUNK_ROWS):
            index = rows[start:start + CHUNK_ROWS]
            yield start, np.concatenate([b[index].astype(np.float64, copy=False) for b in self.blocks], axis=1)

    def standardizer(self, rows, weight):
        """sklearn's StandardScaler with sample weights, fitted on the given rows: weighted mean and std."""
        total = weight.sum()
        s1 = np.zeros(self.n_columns)
        for start, x in self.chunks(rows):
            s1 += weight[start:start + len(x)] @ x
        mean = s1 / total
        s2 = np.zeros(self.n_columns)
        for start, x in self.chunks(rows):
            s2 += weight[start:start + len(x)] @ np.square(x - mean)
        scale = np.sqrt(s2 / total)
        scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
        return mean, scale

    def scores(self, rows, coef, intercept, mean, scale):
        """((x - mean) / scale) @ coef.T + intercept for the given rows; coef (K, p), intercept (K,)."""
        effective = (coef / scale).T                       # (p, K)
        shift = intercept - mean @ effective
        out = np.empty((len(rows), coef.shape[0]))
        for start, x in self.chunks(rows):
            out[start:start + len(x)] = x @ effective + shift
        return out

    def gradient(self, rows, residual, mean, scale):
        """Standardized design transposed times residual (row, K): (p, K) and the residual's sum (K,)."""
        total = np.zeros((self.n_columns, residual.shape[1]))
        for start, x in self.chunks(rows):
            total += x.T @ residual[start:start + len(x)]
        column_sum = residual.sum(axis=0)
        return (total - np.outer(mean, column_sum)) / scale[:, None], column_sum


class Logistic:
    """A fitted logistic regression on standardized inputs: K = 1 (binary) or 3 output columns."""

    def __init__(self, coef, intercept, mean, scale, info):
        self.coef, self.intercept, self.mean, self.scale, self.info = coef, intercept, mean, scale, info

    def raw(self, design, rows):
        z = design.scores(rows, self.coef, self.intercept, self.mean, self.scale)
        return z[:, 0] if self.coef.shape[0] == 1 else z


def fit_logistic(design, rows, y, w, C, option, n_classes, standardizer=None, start=None, gamma=GAMMA):
    """Minimize sum(w l) / S + |coef|^2 / (2 C S), S = sum(w): sklearn's lbfgs objective and tolerances.

    option 'off' is the log-loss, 'on' the focal loss (start it from the log-loss solution of the same configuration).
    """
    mean, scale = standardizer if standardizer is not None else design.standardizer(rows, w)
    K = 1 if n_classes == 2 else n_classes
    p = design.n_columns
    S = w.sum()
    strength = 1.0 / (C * S)
    y = np.asarray(y)

    def unpack(theta):
        theta = theta.reshape(K, p + 1)
        return theta[:, :p], theta[:, p]

    def objective(theta):
        coef, intercept = unpack(theta)
        z = design.scores(rows, coef, intercept, mean, scale)
        if n_classes == 2:
            z = z[:, 0]
            if option == 'off':
                loss = softplus(np.where(y, -z, z))
                d = np.where(y, -np.exp(log_expit(-z)), np.exp(log_expit(z)))   # sigma(z) - y
            else:
                loss, d = focal_binary_terms(z, y.astype(bool), gamma, hessian=False)
            residual = (w * d / S)[:, None]
        else:
            if option == 'off':
                logp = log_softmax(z)
                loss = -logp[np.arange(len(y)), y]
                d = np.exp(logp)
                d[np.arange(len(y)), y] -= 1
            else:
                loss, d = focal_multiclass_terms(z, y, gamma, hessian=False)
            residual = w[:, None] * d / S
        value = float(w @ loss) / S + 0.5 * strength * float(np.sum(coef * coef))
        grad_coef, grad_intercept = design.gradient(rows, residual, mean, scale)
        grad = np.concatenate((grad_coef.T + strength * coef, grad_intercept[:, None]), axis=1)
        return value, grad.ravel()

    theta0 = np.zeros(K * (p + 1)) if start is None else np.concatenate(
        (start.coef, start.intercept[:, None]), axis=1).ravel()
    result = scipy.optimize.minimize(objective, theta0, method='L-BFGS-B', jac=True,
                                     options=dict(maxiter=LOGISTIC_MAX_ITER, maxls=50, gtol=LOGISTIC_TOL,
                                                  ftol=64 * np.finfo(float).eps))
    if not np.isfinite(result.x).all():
        raise RuntimeError(f'logistic regression diverged at C={C:g} ({option})')
    coef, intercept = unpack(result.x)
    info = dict(iterations=int(result.nit), converged=bool(result.success) and result.nit < LOGISTIC_MAX_ITER,
                message=str(result.message), objective=float(result.fun))
    return Logistic(coef.copy(), intercept.copy(), mean, scale, info)


# PCA of Route A's vectors (part 1's fit_pca: standardized, run-weighted, top components).

def fit_pca(vectors, weight, components):
    """One run-weighted PCA of standardized inputs (row, d), fitted only on the given rows; part 1's method.

    Returns the mean, scale and basis (d, components), components in decreasing variance.
    """
    from scipy.linalg import eigh

    x = vectors.astype(np.float64)
    total = weight.sum()
    mean = weight @ x / total
    x -= mean
    scale = np.sqrt(weight @ np.square(x) / total)
    scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
    x /= scale
    x *= np.sqrt(weight[:, None] / total)
    covariance = x.T @ x
    d = x.shape[1]
    _, basis = eigh(covariance, subset_by_index=(d - components, d - 1))
    return mean, scale, basis[:, ::-1].copy()


def pca_scores(vectors, pca):
    mean, scale, basis = pca
    return ((vectors.astype(np.float64) - mean) / scale) @ basis


# The GRU (Recurrent).

def gru_module(n_inputs, units, n_outputs):
    import torch
    from torch import nn

    class GRUHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(n_inputs, units, batch_first=True)
            self.out = nn.Linear(units, n_outputs)

        def forward(self, x):
            h, _ = self.gru(x)
            return self.out(h)

    return GRUHead().to(torch.float32)


def gru_loss(out, y, w, option, n_classes, gamma=GAMMA):
    """Sum of the row-weighted loss over a batch of runs: out (run, pass, outputs), y and w (run, pass)."""
    import torch
    from torch.nn import functional as F

    if n_classes == 2:
        z = out[..., 0]
        if option == 'off':
            loss = F.binary_cross_entropy_with_logits(z, y.float(), reduction='none')
        else:
            u = torch.where(y.bool(), z, -z)
            loss = torch.exp(-gamma * F.softplus(u)) * F.softplus(-u)
    else:
        logp = torch.log_softmax(out, dim=-1)
        log_py = logp.gather(-1, y.long().clamp_min(0)[..., None])[..., 0]
        loss = -log_py
        if option == 'on':
            loss = torch.pow(-torch.expm1(log_py), gamma) * loss
    return (loss * w).sum()


class Recurrent:
    """A fitted GRU and the standardization of its inputs."""

    def __init__(self, state, n_inputs, units, n_outputs, mean, scale, info):
        self.state, self.n_inputs, self.units, self.n_outputs = state, n_inputs, units, n_outputs
        self.mean, self.scale, self.info = mean, scale, info

    def raw(self, X):
        """Raw outputs for padded sequences X (run, pass, inputs) of unstandardized inputs."""
        import torch

        model = gru_module(self.n_inputs, self.units, self.n_outputs)
        model.load_state_dict(self.state)
        model.eval()
        with torch.no_grad():
            out = model(torch.as_tensor((X - self.mean) / self.scale, dtype=torch.float32)).double().numpy()
        return out[..., 0] if self.n_outputs == 1 else out


def _gru_epochs(model, optimizer, X, y, w, runs, option, n_classes, generator):
    import torch

    order = runs[torch.randperm(len(runs), generator=generator).numpy()]
    for start in range(0, len(order), GRU_BATCH_RUNS):
        batch = order[start:start + GRU_BATCH_RUNS]
        total = w[batch].sum()
        if total <= 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        loss = gru_loss(model(X[batch]), y[batch], w[batch], option, n_classes) / total
        loss.backward()
        optimizer.step()


def _gru_value(model, X, y, w, runs, option, n_classes):
    import torch

    with torch.no_grad():
        total = float(w[runs].sum())
        return float(gru_loss(model(X[runs]), y[runs], w[runs], option, n_classes)) / total


def fit_gru(X, y, w, train_runs, units, weight_decay, option, n_classes, seed, epochs=None, validation_runs=None):
    """Fit on the given runs of padded sequences X (run, pass, inputs), labels y and weights w (run, pass; zero for
    padding and for rows outside the head). With validation_runs, train for at most GRU_MAX_EPOCHS and return the
    epoch count with the lowest validation loss (patience GRU_PATIENCE); otherwise train for `epochs`.

    The inputs are standardized on the weighted rows of the training runs."""
    import torch

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rows = w[train_runs] > 0
    values = X[train_runs][rows]
    weights = w[train_runs][rows]
    mean = weights @ values / weights.sum()
    scale = np.sqrt(weights @ np.square(values - mean) / weights.sum())
    scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
    Xt = torch.as_tensor((X - mean) / scale, dtype=torch.float32)
    yt = torch.as_tensor(y)
    wt = torch.as_tensor(w, dtype=torch.float32)
    n_outputs = 1 if n_classes == 2 else n_classes
    model = gru_module(X.shape[-1], units, n_outputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=GRU_LEARNING_RATE, weight_decay=weight_decay)
    history = []
    best_loss, best_epoch, anchor, last_improvement = math.inf, 0, math.inf, 0
    n_epochs = GRU_MAX_EPOCHS if validation_runs is not None else epochs
    for epoch in range(1, n_epochs + 1):
        model.train()
        _gru_epochs(model, optimizer, Xt, yt, wt, train_runs, option, n_classes, generator)
        if validation_runs is None:
            continue
        model.eval()
        value = _gru_value(model, Xt, yt, wt, validation_runs, option, n_classes)
        if not math.isfinite(value):
            raise RuntimeError(f'nonfinite GRU validation loss in epoch {epoch}')
        history.append(value)
        if value < best_loss:
            best_loss, best_epoch = value, epoch
        if value < anchor - GRU_MIN_DELTA:
            anchor, last_improvement = value, epoch
        if epoch - last_improvement >= GRU_PATIENCE:
            break
    info = dict(epochs=n_epochs if validation_runs is None else best_epoch,
                validation=history if validation_runs is not None else None)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    return Recurrent(state, X.shape[-1], units, n_outputs, mean, scale, info), info['epochs']
