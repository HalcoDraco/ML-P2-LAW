"""Exact shortest-route validator from the recorded study."""
from collections import deque

SIDE = 20
CELLS = SIDE * SIDE


def near(i):
    r, c = divmod(i, SIDE)
    for dr, dc in ((-1,0), (1,0), (0,-1), (0,1)):
        y, x = r+dr, c+dc
        if 0 <= y < SIDE and 0 <= x < SIDE:
            yield y*SIDE+x


def distances(allowed, start):
    parent, distance = {start: -1}, {start: 0}
    pending = deque([start])
    while pending:
        i = pending.popleft()
        for n in near(i):
            if allowed[n] and n not in distance:
                parent[n] = i
                distance[n] = distance[i] + 1
                pending.append(n)
    return distance, parent


def solution(grid):
    start, goal = grid.index(3), grid.index(4)
    d, p = distances([x != 1 for x in grid], start)
    ids = grid.copy()
    i = p[goal]
    while i != start:
        ids[i] = 5
        i = p[i]
    return ids, d[goal]


def metrics(grid, generated, shortest):
    start, goal = grid.index(3), grid.index(4)
    pred = generated[0].tolist()
    path = {i for i, x in enumerate(pred) if x == 5}
    path_valid = False
    if pred[start] == 3 and pred[goal] == 4 and len(path) == shortest-1 and all(grid[i]!=1 for i in path):
        d, _ = distances([i in path or i in (start,goal) for i in range(CELLS)], start)
        path_valid = d.get(goal) == shortest
    layout = sum((2 if x == 5 else x) == y for x,y in zip(pred, grid))
    return dict(valid=bool(path_valid and layout == CELLS), path=path_valid, layout_matches=layout,
                tokens=pred)
