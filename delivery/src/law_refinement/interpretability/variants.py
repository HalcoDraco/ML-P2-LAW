"""Model-free, verified Sudoku and Maze prompt revisions for the interpretability study."""
from collections import deque
import random
import sys
from pathlib import Path

from law_refinement.interpretability import LAB


def sudoku_solutions(cells, limit=2):
    """Independent MRV verifier; an exhausted budget is never called uniqueness."""
    cells = cells.copy()
    rows, cols, boxes = [0]*9, [0]*9, [0]*9
    for i, value in enumerate(cells):
        if not value:
            continue
        r, c = divmod(i, 9)
        box, bit = r//3*3+c//3, 1 << value
        if (rows[r] | cols[c] | boxes[box]) & bit:
            return 0, None
        rows[r] |= bit
        cols[c] |= bit
        boxes[box] |= bit
    count, first, nodes = 0, None, 0
    def search():
        nonlocal count, first, nodes
        nodes += 1
        if nodes > 20000:
            raise ValueError("Sudoku verification node budget")
        best, options, size = None, 0, 10
        for i, value in enumerate(cells):
            if value:
                continue
            r, c = divmod(i, 9)
            possible = 1022 & ~(rows[r] | cols[c] | boxes[r//3*3+c//3])
            n = possible.bit_count()
            if n == 0:
                return
            if n < size:
                best, options, size = i, possible, n
                if n == 1:
                    break
        if best is None:
            count += 1
            if first is None:
                first = cells.copy()
            return
        r, c = divmod(best, 9)
        box = r//3*3+c//3
        while options and count < limit:
            bit = options & -options
            options -= bit
            cells[best] = bit.bit_length()-1
            rows[r] |= bit; cols[c] |= bit; boxes[box] |= bit
            search()
            rows[r] ^= bit; cols[c] ^= bit; boxes[box] ^= bit
            cells[best] = 0
    search()
    return count, first


def sudoku_tokens(cells):
    return [x for r in range(9) for x in (*cells[9*r:9*r+9], 10)][:-1]


def sudoku_case(seed):
    # The lab's seeded fill and removal order; faster independent uniqueness checks.
    sys.path.insert(0, str(LAB))
    from sudoku_generator import _fill_grid
    rng = random.Random(seed)
    board = [[0]*9 for _ in range(9)]
    assert _fill_grid(board, rng)
    target = [x for row in board for x in row]
    grid = target.copy()
    order = list(range(81)); rng.shuffle(order)
    for i in order:
        if sum(v != 0 for v in grid) <= 30:
            break
        old, grid[i] = grid[i], 0
        try:
            unique = sudoku_solutions(grid)[0] == 1
        except ValueError:
            unique = False
        if not unique:
            grid[i] = old
    count, solved = sudoku_solutions(grid)
    assert count == 1 and solved == target
    trades = []
    for r in range(9):
        for s in range(r+1, 9):
            for c in range(9):
                for d in range(c+1, 9):
                    if r//3 != s//3 and c//3 != d//3:
                        continue
                    ids = [r*9+c, r*9+d, s*9+c, s*9+d]
                    a, b, x, y = [target[i] for i in ids]
                    if a != b and a == y and b == x:
                        trades.append(ids)
    rng.shuffle(trades)
    local = None
    for ids in trades:
        changed = target.copy()
        for i, value in zip(ids, [target[ids[1]], target[ids[0]], target[ids[3]], target[ids[2]]]):
            changed[i] = value
        new_grid = [changed[i] if v else 0 for i, v in enumerate(grid)]
        if new_grid == grid:
            continue
        try:
            count, solved = sudoku_solutions(new_grid)
        except ValueError:
            continue
        if count == 1 and solved == changed:
            local = dict(kind="local_constraint_trade", grid=sudoku_tokens(new_grid),
                         target=sudoku_tokens(changed), changed_solution_cells=ids,
                         changed_givens=[i for i in ids if grid[i]])
            break
    if local is None:
        return None
    a, b = rng.sample(sorted(set(grid)-{0}), 2)
    def swap(x):
        return b if x == a else a if x == b else x
    renamed = dict(kind="digit_renaming", grid=sudoku_tokens([swap(x) for x in grid]),
                   target=sudoku_tokens([swap(x) for x in target]), swapped_digits=[a, b])
    count, solved = sudoku_solutions([swap(x) for x in grid])
    assert count == 1 and solved == [swap(x) for x in target]
    return dict(id=f"sudoku_{seed}", grid=sudoku_tokens(grid), target=sudoku_tokens(target),
                givens=sum(v != 0 for v in grid), variants=[renamed, local])


def neighbors(i):
    r, c = divmod(i, 20)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        y, x = r+dr, c+dc
        if 0 <= y < 20 and 0 <= x < 20:
            yield 20*y+x


def maze_solution(grid):
    start, goal = grid.index(3), grid.index(4)
    parent = {start: None}
    queue = deque([start])
    while queue and goal not in parent:
        i = queue.popleft()
        for j in neighbors(i):
            if grid[j] != 1 and j not in parent:
                parent[j] = i
                queue.append(j)
    if goal not in parent:
        return None, None
    result = grid.copy()
    i, distance = goal, 0
    while i != start:
        i = parent[i]
        distance += 1
        if i != start:
            result[i] = 5
    return result, distance


def maze_case(index, grid):
    rng = random.Random(20261126200+index)
    target, distance = maze_solution(grid)
    if target is None:
        return None
    old_goal = grid.index(4)
    r, c = divmod(old_goal, 20)
    goals = [i for i, v in enumerate(grid) if v == 2 and
             1 <= abs(i//20-r) + abs(i%20-c) <= 4]
    rng.shuffle(goals)
    changed_goal = None
    for goal in goals:
        revised = grid.copy()
        revised[old_goal], revised[goal] = 2, 4
        _, length = maze_solution(revised)
        if length is not None and length >= 2:
            changed_goal = dict(kind="goal_relocation", grid=revised, distance=length,
                                old_goal=old_goal, new_goal=goal)
            break
    walls = [i for i, v in enumerate(target) if v == 5]
    rng.shuffle(walls)
    changed_wall = None
    for wall in walls:
        revised = grid.copy(); revised[wall] = 1
        _, length = maze_solution(revised)
        if length is not None and length > distance:
            changed_wall = dict(kind="path_obstruction", grid=revised, distance=length,
                                new_wall=wall, old_distance=distance)
            break
    if changed_goal is None or changed_wall is None:
        return None
    return dict(id=f"maze_{index}", grid=grid, distance=distance,
                variants=[changed_goal, changed_wall])
