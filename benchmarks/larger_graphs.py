#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Causal discovery on larger graphs: every PyCausalSim method against a known answer.

Random graphs of 5 to 20 variables, sparse and dense, with strong and weak effects.
Every variable is scaled to unit variance, so no method can read the causal order off
the variances. Graphs are graded against what the data can identify: the equivalence
class for Gaussian noise, the full graph for non-Gaussian noise. Also runs on the protein
signalling data of Sachs et al. (2005), whose consensus graph is known from experiments.

Defaults were chosen on other seeds; those here start at 50000.

    pip install joblib
    python benchmarks/larger_graphs.py --graphs 30 --jobs 2
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from known_answers import cpdag, edges_of  # noqa: E402

from pycausalsim.discovery import CausalDiscovery  # noqa: E402

warnings.filterwarnings("ignore")
FIRST_SEED = 50000
# variables, average neighbours, rows, range of effect sizes before scaling
SETTINGS = [(5, 2, 1000, (0.5, 1.5)), (10, 2, 1000, (0.5, 1.5)), (10, 4, 1000, (0.5, 1.5)),
            (20, 3, 300, (0.5, 1.5)), (20, 3, 1000, (0.5, 1.5)), (20, 3, 1000, (0.1, 0.5)),
            (20, 5, 1000, (0.5, 1.5))]
SACHS = ("https://raw.githubusercontent.com/cmu-phil/example-causal-datasets/main/real/sachs/"
         "data/sachs.2005.continuous.txt")
SACHS_GRAPH = {  # consensus network, Sachs et al. (2005), 17 edges
    "raf": ["pkc", "pka"], "mek": ["raf", "pkc", "pka"], "erk": ["mek", "pka"], "akt": ["erk", "pka"],
    "plc": [], "pip2": ["plc", "pip3"], "pip3": ["plc"], "pkc": [], "pka": ["pkc"],
    "p38": ["pkc", "pka"], "jnk": ["pkc", "pka"]}


def world(seed, d, neighbours, n, effects, gaussian):
    rng = np.random.default_rng(seed)
    order, names = rng.permutation(d), [f"v{i}" for i in range(d)]
    parents = {v: [] for v in names}
    for i in range(d):
        for j in range(i + 1, d):
            if rng.random() < neighbours / (d - 1):
                parents[names[order[j]]].append(names[order[i]])
    X = {}
    for k in order:
        v = names[k]
        noise = rng.normal(size=n) if gaussian else rng.uniform(-1.73, 1.73, n)
        X[v] = sum(rng.choice([-1, 1]) * rng.uniform(*effects) * X[q] for q in parents[v])
        X[v] = X[v] + noise * rng.uniform(0.7, 1.3)
        X[v] = X[v] / X[v].std()
    return names, parents, pd.DataFrame(X)[names]


def errors(got, truth):
    """Pairs whose connection is wrong: missing, extra or pointing the wrong way."""
    pairs = {frozenset(e) for e in got | truth}
    return sum({e for e in got if set(e) == p} != {e for e in truth if set(e) == p} for p in pairs)


def methods(df, gaussian):
    def learn(method, **kw):
        return lambda: edges_of(CausalDiscovery(random_state=0).discover(df, method=method, **kw))

    if not gaussian:
        return {"LiNGAM": learn("lingam"), "LiNGAM, 0.7.0 pruning": learn("lingam", prune="test")}
    return {"BOSS": learn("boss"), "BOSS, one start": learn("boss", restarts=1), "GES": learn("ges"),
            "hybrid": learn("hybrid", alpha=0.01), "PC": learn("pc", alpha=0.01),
            "PC, max_p": learn("pc", alpha=0.01, colliders="max_p")}


def run(df, names, parents, gaussian, **label):
    dag = edges_of(parents)
    truth, rows = cpdag(names, parents) if gaussian else dag, []
    for name, f in methods(df, gaussian).items():
        t = time.perf_counter()
        got = f()
        secs = time.perf_counter() - t
        skel_got, skel_true = {frozenset(e) for e in got}, {frozenset(e) for e in dag}
        rows.append({**label, "method": name, "errors": errors(got, truth), "seconds": secs,
                     "found": len(skel_got & skel_true), "extra": len(skel_got - skel_true),
                     "edges": len(skel_true)})
    return rows


def one(seed, setting, gaussian):
    d, neighbours, n, effects = setting
    names, parents, df = world(seed, d, neighbours, n, effects, gaussian)
    label = f"{d} vars, {neighbours} nbrs, n={n}" + (", weak" if effects[1] < 1 else "")
    return run(df, names, parents, gaussian, graph=seed, setting=label,
               noise="Gaussian" if gaussian else "non-Gaussian")


def sachs():
    with urllib.request.urlopen(SACHS) as r:
        df = pd.read_csv(io.StringIO(r.read().decode()), sep="\t")
    df.columns = [c.lower() for c in df.columns]
    df = np.log(df[list(SACHS_GRAPH)])
    df = (df - df.mean()) / df.std()
    return pd.DataFrame(run(df, list(SACHS_GRAPH), SACHS_GRAPH, True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--graphs", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="larger_graphs.csv")
    args = ap.parse_args()
    jobs = [(FIRST_SEED + s, c, g) for g in (True, False) for c in SETTINGS for s in range(args.graphs)]
    f = pd.DataFrame(sum(Parallel(args.jobs)(delayed(one)(*j) for j in jobs), []))
    f.to_csv(args.out, index=False)
    order = list(dict.fromkeys(f.setting))
    for value in ("errors", "seconds"):
        print(f"\nAverage {value} per graph\n")
        print(f.pivot_table(index=["noise", "method"], columns="setting", values=value)[order].round(2).to_string())
    print("\nSachs protein data, 17 known edges\n")
    print(sachs()[["method", "found", "extra", "errors", "seconds"]].round(2).to_string(index=False))
