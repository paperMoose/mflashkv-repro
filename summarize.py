"""Summarize runs/*.json into a table: median and worst layer per variant."""

import glob
import json
import sys

import numpy as np

VARIANTS = ["1-A", "2-M", "2-A", "prev", "rand"]

files = sorted(sys.argv[1:] or glob.glob("runs/*.json"))
for f in files:
    d = json.load(open(f))
    m, L = d["meta"], d["layers"]
    print(f"\n## {m['model'].split('/')[-1]} / {m['corpus']} / {m['n_ctx']} tokens / top-{m['topk']} of 16-tok blocks")
    print(f"{'variant':8} {'omit med':>9} {'omit worst':>11} {'mass med':>9} {'mass vs true':>13} {'out_err med':>12} {'out_err worst':>14}")
    true_mass = np.array([r["true"]["mass"] for r in L])
    true_err = np.array([r["true"]["out_err"] for r in L])
    print(f"{'true':8} {0:9.3f} {0:11.3f} {np.median(true_mass):9.3f} {'':>13} {np.median(true_err):12.3f} {true_err.max():14.3f}")
    for v in VARIANTS:
        omit = np.array([r[v]["omit"] for r in L])
        mass = np.array([r[v]["mass"] for r in L])
        err = np.array([r[v]["out_err"] for r in L])
        print(f"{v:8} {np.median(omit):9.3f} {omit.max():11.3f} {np.median(mass):9.3f} {np.median(mass - true_mass):+13.3f} {np.median(err):12.3f} {err.max():14.3f}")
