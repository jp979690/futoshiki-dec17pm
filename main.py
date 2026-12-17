#!/usr/bin/env python3
# Revision: kit examples re-run after the queue rewrite.
"""Futoshiki Blitz solver.

Each cell keeps a bitmask of possible values. Propagation to a
fixed point: a cell with one value left removes it from its row
and column, and every inequality trims the smaller cell below
the larger cell's maximum and the larger cell above the smaller
cell's minimum, so bounds travel through empty cells too. Then
branch on the open cell with the fewest values left.

Reads the batch from the single file in /input and writes the
solved grids to the matching file in /output. Run by hand with
no /input file, it reads stdin and prints instead, so the
brief's sample command works locally.
"""

import os
import sys
from collections import deque


def propagate(masks, n, peers, bounds, queue):
    """Trim masks in place; return False on a contradiction.

    Queue-driven: only cells whose mask just shrank are
    revisited. A singleton clears its value from its row and
    column peers; an inequality trims the smaller cell below
    the larger cell's maximum and the larger cell above the
    smaller cell's minimum, so bounds travel through empty
    cells too. ``bounds[cell]`` lists (other, cell_is_smaller).
    """
    in_queue = [False] * (n * n)
    work = deque()
    for cell in queue:
        if not in_queue[cell]:
            in_queue[cell] = True
            work.append(cell)
    while work:
        cell = work.popleft()
        in_queue[cell] = False
        mask = masks[cell]
        if mask == 0:
            return False
        if not mask & (mask - 1):
            for peer in peers[cell]:
                if masks[peer] & mask:
                    masks[peer] &= ~mask
                    if masks[peer] == 0:
                        return False
                    if not in_queue[peer]:
                        in_queue[peer] = True
                        work.append(peer)
        for other, cell_is_smaller in bounds[cell]:
            if cell_is_smaller:
                # other must exceed this cell's minimum value.
                small_min = (mask & -mask).bit_length()
                trimmed = masks[other] & ~((1 << small_min) - 1)
            else:
                # other must stay below this cell's maximum value.
                big_max = mask.bit_length()
                trimmed = masks[other] & ((1 << (big_max - 1)) - 1)
            if trimmed != masks[other]:
                if trimmed == 0:
                    return False
                masks[other] = trimmed
                if not in_queue[other]:
                    in_queue[other] = True
                    work.append(other)
    return True


def solve(masks, n, peers, bounds, queue):
    """Return the solved masks, or None if this branch fails."""
    masks = masks[:]
    if not propagate(masks, n, peers, bounds, queue):
        return None
    # Branch on the open cell with the fewest values left.
    best, best_count = -1, n + 1
    for idx, mask in enumerate(masks):
        count = mask.bit_count()
        if 1 < count < best_count:
            best, best_count = idx, count
    if best < 0:
        return masks
    values = masks[best]
    while values:
        bit = values & -values
        values &= values - 1
        trial = masks[:]
        trial[best] = bit
        solved = solve(trial, n, peers, bounds, [best])
        if solved is not None:
            return solved
    return None


def solve_batch(numbers):
    """Parse the whole batch and return the output text."""
    pos = 0
    total = numbers[pos]
    pos += 1
    out_lines = []
    for _ in range(total):
        n, k = numbers[pos], numbers[pos + 1]
        pos += 2
        full = (1 << n) - 1
        masks = []
        for _cell in range(n * n):
            given = numbers[pos]
            pos += 1
            masks.append((1 << (given - 1)) if given else full)
        peers = []
        for r in range(n):
            for c in range(n):
                peers.append([r * n + k for k in range(n) if k != c]
                             + [k * n + c for k in range(n) if k != r])
        bounds = [[] for _cell in range(n * n)]
        for _rule in range(k):
            r1, c1, r2, c2 = numbers[pos:pos + 4]
            pos += 4
            small, big = r1 * n + c1, r2 * n + c2
            bounds[small].append((big, True))
            bounds[big].append((small, False))
        solved = solve(masks, n, peers, bounds, range(n * n))
        for r in range(n):
            row = [str(solved[r * n + c].bit_length())
                   for c in range(n)]
            out_lines.append(" ".join(row))
    return "\n".join(out_lines) + "\n"


def main():
    inputs = []
    if os.path.isdir("/input"):
        inputs = [name for name in sorted(os.listdir("/input"))
                  if name.endswith(".in")]
    if inputs:
        name = inputs[0]
        with open(os.path.join("/input", name), "rb") as handle:
            numbers = list(map(int, handle.read().split()))
        os.makedirs("/output", exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join("/output", out_name), "w") as handle:
            handle.write(solve_batch(numbers))
    else:
        numbers = list(map(int, sys.stdin.buffer.read().split()))
        sys.stdout.write(solve_batch(numbers))


if __name__ == "__main__":
    main()
