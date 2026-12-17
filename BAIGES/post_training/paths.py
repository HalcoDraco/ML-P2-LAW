"""Exact shortest-path supervision for the lab's [maze | solution] token layout."""

from functools import lru_cache
from math import isqrt

import numpy as np
import torch

WALL, OPEN, START, GOAL, PATH = 1, 2, 3, 4, 5


@lru_cache(maxsize=2048)
def layers(board: bytes):
    """Shortest-path DAG by BFS level. Cache only geometry, never predictions."""
    n = isqrt(len(board))
    if n * n != len(board) or board.count(START) != 1 or board.count(GOAL) != 1:
        raise ValueError("Expected a square maze with one start and one goal")
    source, target = board.index(START), board.index(GOAL)
    parents = {source: []}
    depth = {source: 0}
    queue = [source]
    for u in queue:
        if u == target:
            break
        for v in (u - n, u + n, u - 1, u + 1):
            if not 0 <= v < n * n or abs(v % n - u % n) > 1 or board[v] == WALL:
                continue
            if v not in depth:
                depth[v] = depth[u] + 1
                parents[v] = []
                queue.append(v)
            if depth[v] == depth[u] + 1:
                parents[v].append(u)
    if target not in depth:
        raise ValueError("Unreachable maze goal")

    # Keep only ancestors of G. Columns are cell index and up to four parent
    # slots within the previous level. -1 means an absent edge.
    levels = []
    cells = [target]
    while cells != [source]:
        prev = sorted({p for v in cells for p in parents[v]})
        block = np.full((len(cells), 5), -1, dtype=np.int32)
        for i, v in enumerate(cells):
            block[i, 0] = len(board) if v == target else v  # no gain at G
            block[i, 1 : 1 + len(parents[v])] = [prev.index(p) for p in parents[v]]
        levels.append(block)
        cells = prev
    result = np.full((len(levels), max(map(len, levels)), 5), -1, dtype=np.int32)
    for i, block in enumerate(reversed(levels)):
        result[i, : len(block)] = block
    return result


def pack(grids):
    batch, size = grids.shape
    graphs = [layers(row.tobytes()) for row in grids.to("cpu", torch.uint8).numpy()]
    depth = max(g.shape[0] for g in graphs)
    width = max(g.shape[1] for g in graphs)
    graph = np.full((depth, batch, width, 5), -1, dtype=np.int32)
    for i, g in enumerate(graphs):
        graph[: len(g), i, : g.shape[1]] = g
        # Shorter mazes retain the terminal score via a single zero-cost edge.
        graph[len(g) :, i, 0, :2] = (size, 0)
    return torch.as_tensor(graph, device=grids.device, dtype=torch.long)


def path_dp(grids, gain, *, nearest):
    """Max-sum with traceback or differentiable log-sum-exp over all valid paths."""
    graph = pack(grids)
    cells, parents = graph[..., 0], graph[..., 1:]
    b = torch.arange(len(grids), device=grids.device)
    weights = torch.nn.functional.pad(gain, (0, 1))[b[:, None], cells]
    scores = gain.new_zeros((len(grids), graph.size(2)))
    choices = []
    for pred, weight in zip(parents.unbind(), weights.unbind()):
        candidates = scores[b[:, None, None], pred].masked_fill(pred < 0, -torch.inf)
        if nearest:
            scores, edge = candidates.max(-1)
            choices.append(pred.gather(-1, edge.unsqueeze(-1)).squeeze(-1))
        else:
            # logsumexp over an all -inf padding row has undefined derivatives.
            scores = candidates.masked_fill(pred[..., :1] < 0, 0.0).logsumexp(-1)
        scores = scores + weight
    if not nearest:
        return scores[:, 0]
    target = torch.nn.functional.pad(grids, (0, 1))
    slot = torch.zeros_like(b)
    for cell, parent in zip(reversed(cells.unbind()), reversed(choices)):
        target[b, cell[b, slot]] = PATH
        slot = parent[b, slot]
    return target[:, :-1]


def path_loss(log_p, tokens, mask, variant):
    """Return per-slot contributions, matching LAW's sum over generated slots."""
    grids, _ = tokens.chunk(2, dim=1)
    p = log_p[:, grids.size(1) :].float()
    if variant == "nearest":
        # Each selected cell replaces OPEN with PATH. This is the decrease in
        # Hamming distance even when argmax predicts a wall or an invalid token.
        pred = p.detach().argmax(-1)
        gain = (pred == PATH).float() - (pred == OPEN).float()
        target = path_dp(grids, gain, nearest=True)
        loss = -p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    elif variant == "semantic":
        # Factor out the unmarked board, including walls, endpoints and open
        # cells outside the shortest-path DAG. The remaining factors are odds.
        gain = p[..., PATH] - p[..., OPEN]
        mass = path_dp(grids, gain, nearest=False)
        board = p.gather(-1, grids.unsqueeze(-1)).squeeze(-1).sum(-1)
        loss = (-(board + mass) / grids.size(1))[:, None].expand_as(grids)
    else:
        raise ValueError(variant)
    return torch.nn.functional.pad(loss, (grids.size(1), 0)) * mask
