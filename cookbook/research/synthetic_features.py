"""Build causal spot-return features and forward realized-variance labels.

Usage: python cookbook/research/synthetic_features.py synthetic-run features.csv
Uses only Python's standard library. Reads the example generator's market.csv.
This is an illustrative supervised-learning dataset, not a volatility model.
"""

import argparse
import csv
import math
from itertools import groupby
from pathlib import Path


def rows_for_path(rows, lookback, horizon):
    rows = list(rows)
    if not rows:
        return
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(len(rows))):
        raise ValueError("path steps must be contiguous and start at zero")
    spots = [float(row["spot"]) for row in rows]
    if not all(math.isfinite(s) and s > 0 for s in spots):
        raise ValueError("nonpositive or nonfinite spot")
    ts = [int(row["ts_ns"]) for row in rows]
    if len(ts) < 2:
        return
    dt = ts[1] - ts[0]
    if dt <= 0 or any(b - a != dt for a, b in zip(ts, ts[1:])):
        raise ValueError("expected equally spaced calendar timestamps")
    annualization = 365 * 86_400 * 10**9 / dt
    returns = [math.log(b) - math.log(a) for a, b in zip(spots, spots[1:])]
    path_id = int(rows[0]["path_id"])
    # Deterministic whole-path split. Example scenarios cycle by path_id % 4;
    # this split tests new paths, not unseen scenarios/model families.
    bucket = (path_id // 4) % 10
    split = "train" if bucket < 7 else "validation" if bucket < 9 else "test"
    for t in range(lookback, len(spots) - horizon):
        past = returns[t - lookback : t]
        future = returns[t : t + horizon]
        yield [path_id, t, ts[t], split, *past,
               annualization * sum(x * x for x in future) / horizon]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()
    if args.lookback < 1 or args.horizon < 1:
        parser.error("lookback and horizon must be positive")
    if not (args.run / "COMPLETE").is_file():
        parser.error("incomplete experiment: missing COMPLETE marker")
    with (args.run / "market.csv").open(newline="") as source, args.output.open("x", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["path_id", "step", "ts_ns", "split",
                         *[f"return_lag_{i}" for i in range(args.lookback - 1, -1, -1)],
                         "target_annualized_realized_variance"])
        previous = -1
        count = 0
        for key, group in groupby(csv.DictReader(source), key=lambda row: row["path_id"]):
            if int(key) <= previous:
                raise ValueError("paths must be contiguous and increasing")
            previous = int(key)
            for row in rows_for_path(group, args.lookback, args.horizon):
                writer.writerow(row)
                count += 1
        print(f"Wrote {count} supervised rows. Metadata and target are not features.")


if __name__ == "__main__":
    main()
