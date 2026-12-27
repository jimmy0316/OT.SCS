"""Offline random-ranking control on the same ex-post universe and shoulder exit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from audit_feedback import IMPROVED, sample, phase4, engine, pd, np


def batch(args):
    data, seeds = args
    panel, frame, days = sample(data)
    x = frame[frame.date >= days[0]]
    accounts = {}
    for seed in seeds:
        ranks = pd.Series(np.random.default_rng(seed).random(len(x)), index=x.index)
        order = phase4.orders_for(x, ranks)
        nav, _ = engine.replay(panel, order, days, "base", shoulder=True)
        accounts[seed] = nav.ret
        if seed % 100 == 0:
            print("random account", seed, flush=True)
    return pd.DataFrame(accounts)


def pbo(values):
    # 1000 groups of 21 distinct random strategies. Groups can overlap.
    rng = np.random.default_rng(42)
    groups = np.array(
        [rng.choice(values.shape[1], 21, replace=False) for _ in range(1000)]
    )
    parts = np.array_split(np.arange(len(values)), 8)
    below = np.zeros(len(groups))
    for subset in combinations(range(8), 4):
        mask = np.zeros(len(values), dtype=bool)
        mask[np.concatenate([parts[i] for i in subset])] = True
        a, b = values[mask], values[~mask]
        train = (a.mean(axis=0) / a.std(axis=0, ddof=1))[groups]
        test = (b.mean(axis=0) / b.std(axis=0, ddof=1))[groups]
        best = test[np.arange(len(groups)), train.argmax(axis=1), None]
        rank = (test < best).sum(axis=1) + ((test == best).sum(axis=1) + 1) / 2
        below += rank <= 11
    return below / 70


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=IMPROVED / "data")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    batches = [(args.data, range(i, 1000, args.workers)) for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        r = pd.concat(list(pool.map(batch, batches)), axis=1).sort_index(axis=1)
    if r.shape != (1473, 1000) or r.isna().any().any():
        raise ValueError("Incomplete accounts")
    growth = (1 + r).cumprod()
    d = (growth / growth.cummax().clip(lower=1) - 1).min()
    cum = growth.iloc[-1] - 1
    print(
        "mean cumulative, MDD, probability above 99%, estimated chance in 20 independent draws"
    )
    print(cum.mean(), d.mean(), (cum > 0.99).mean(), 1 - (cum <= 0.99).mean() ** 20)
    scores = pbo(r.to_numpy())
    print("fraction of groups with PBO <= 27/70", np.mean(scores <= 27 / 70))


if __name__ == "__main__":
    main()
