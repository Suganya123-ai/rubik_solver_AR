"""Pilot-study results: study_summary.csv (+ typed-in NASA-TLX sheets) -> table, paired comparison, chart.

    python -m app.logging.study_report                      # data/sessions/study_summary.csv, docs/study/tlx_entry.csv
    python -m app.logging.study_report --summary X.csv --tlx Y.csv --out data/study_results

Time = Start to "done" (duration_s). Errors per tray = missing + extra (distractor left on) + wrong section, read by
the camera at the end of every trial in every condition (the experimenter notes any disagreement by eye).
Small samples: medians, per-person differences and an exact Wilcoxon signed-rank test; report it as a pilot.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics as st
from pathlib import Path

from app.config import ROOT

TLX_SCALES = ["mental", "physical", "temporal", "performance", "effort", "frustration"]
NAMES = {"A": "A - Paper count sheet", "B": "B - Station check", "C": "C - AR glasses"}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_trials(path: Path) -> dict[tuple[str, str], dict]:
    """(participant, condition) -> last trial row (a repeated trial replaces the earlier one)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["participant"] in ("", "anon"):
                continue
            errs = [_f(r.get(k)) or 0 for k in ("final_missing", "final_extra", "final_misplaced")]
            out[(r["participant"], r["condition"])] = {
                "time": _f(r["duration_s"]), "errors": sum(errs), "missing": errs[0], "extra": errs[1],
                "misplaced": errs[2], "misaligned": _f(r.get("final_misaligned")) or 0,
                "checks": _f(r.get("station_checks")) or 0, "trial": r.get("trial")}
    return out


def load_tlx(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals = [_f(r.get(k)) for k in TLX_SCALES]
            if not r.get("participant") or any(v is None for v in vals):
                continue
            out[(r["participant"], r["condition"].strip().upper())] = {
                "tlx": sum(vals) / len(vals), "confidence": _f(r.get("confidence"))}
    return out


def wilcoxon_exact(diffs: list[float]) -> float | None:
    """Two-sided exact Wilcoxon signed-rank p-value (zeros dropped, tied |d| get average ranks)."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return None
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    if n > 20:  # normal approximation
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        return math.erfc(abs(w - mu) / sd / math.sqrt(2))
    hits = sum(abs(sum(r for r, s in zip(ranks, signs) if s) - mu) >= abs(w - mu) - 1e-9
               for signs in itertools.product((0, 1), repeat=n))
    return hits / 2 ** n


def _desc(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    q = st.quantiles(xs, n=4) if len(xs) > 1 else [xs[0]] * 3
    return {"n": len(xs), "mean": st.mean(xs), "sd": st.stdev(xs) if len(xs) > 1 else 0.0,
            "median": st.median(xs), "q1": q[0], "q3": q[2]}


def analyse(trials: dict, tlx: dict) -> dict:
    conds = sorted({c for _, c in trials})
    per = {}
    for c in conds:
        rows = [v for (p, cc), v in trials.items() if cc == c]
        tl = [v for (p, cc), v in tlx.items() if cc == c]
        per[c] = {"time": _desc([r["time"] for r in rows]), "errors": _desc([r["errors"] for r in rows]),
                  "error_free": sum(r["errors"] == 0 for r in rows) / len(rows) if rows else None,
                  "misaligned": _desc([r["misaligned"] for r in rows]),
                  "extra_left_on": sum(r["extra"] > 0 for r in rows),
                  "checks": _desc([r["checks"] for r in rows]),
                  "tlx": _desc([t["tlx"] for t in tl]), "confidence": _desc([t["confidence"] for t in tl])}
    pairs = {}
    for a, b in (("A", "C"), ("B", "C"), ("A", "B")):
        people = sorted({p for p, c in trials if c == a} & {p for p, c in trials if c == b})
        if not people:
            continue
        res = {"n": len(people)}
        for key, src in (("time", trials), ("errors", trials), ("tlx", tlx)):
            ds = [src[(p, a)][key] - src[(p, b)][key] for p in people if (p, a) in src and (p, b) in src]
            if not ds:
                continue
            res[key] = {"n": len(ds), "median_diff": st.median(ds), "mean_diff": st.mean(ds),
                        "b_better": sum(x > 0 for x in ds), "p_exact": wilcoxon_exact(ds)}
            if key == "time":
                res[key]["median_pct_faster"] = st.median(
                    [100 * (trials[(p, a)]["time"] - trials[(p, b)]["time"]) / trials[(p, a)]["time"]
                     for p in people if trials[(p, a)]["time"]])
        pairs[f"{a}_vs_{b}"] = res
    return {"conditions": per, "paired": pairs, "participants": sorted({p for p, _ in trials})}


def _m(d, k="median", fmt="{:.0f}"):
    return fmt.format(d[k]) if d.get("n") else "-"


def to_markdown(r: dict) -> str:
    L = [f"# Pilot study results (n = {len(r['participants'])} participants)", "",
         "| Condition | Trials | Time, median [IQR] s | Time, mean ± SD s | Errors / tray (mean) | Error-free trays "
         "| Distractor left on | NASA-TLX (0-100) | Confidence (1-5) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, v in r["conditions"].items():
        t, e = v["time"], v["errors"]
        L.append(f"| {NAMES.get(c, c)} | {t.get('n', 0)} | {_m(t)} [{_m(t, 'q1')}-{_m(t, 'q3')}] | "
                 f"{_m(t, 'mean')} ± {_m(t, 'sd')} | {_m(e, 'mean', '{:.2f}')} | "
                 f"{v['error_free'] * 100:.0f}% | {v['extra_left_on']} | {_m(v['tlx'], 'mean', '{:.0f}')} | "
                 f"{_m(v['confidence'], 'median', '{:.0f}')} |")
    L += ["", "Paired (same people, both conditions). Difference = first minus second; positive = second is "
          "better (faster / fewer errors / lower workload).", "",
          "| Comparison | People | Time: median saving | Median % faster | Faster with 2nd | p (exact) "
          "| Errors: mean diff | p | TLX: mean diff | p |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["paired"].items():
        t, e, x = v.get("time", {}), v.get("errors", {}), v.get("tlx", {})
        p = lambda d: "-" if d.get("p_exact") is None else f"{d['p_exact']:.3f}"  # noqa: E731
        L.append(f"| {k.replace('_vs_', ' vs ')} | {v['n']} | {t.get('median_diff', 0):.0f} s | "
                 f"{t.get('median_pct_faster', 0):.0f}% | {t.get('b_better', 0)}/{t.get('n', 0)} | {p(t)} | "
                 f"{e.get('mean_diff', 0):.2f} | {p(e)} | {x.get('mean_diff', 0) if x else 0:.0f} | {p(x)} |")
    L += ["", "Errors are read by the camera at the end of each trial (missing + distractor on tray + wrong "
          "section). Pilot with novices and paper instruments: descriptive, not powered for significance."]
    return "\n".join(L) + "\n"


def chart(trials: dict, tlx: dict, r: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(r["conditions"])
    col = {"A": "#8a94a6", "B": "#e0a030", "C": "#1f9d8f"}
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    people = r["participants"]
    for p in people:
        xs = [i for i, c in enumerate(conds) if (p, c) in trials]
        ax[0].plot(xs, [trials[(p, conds[i])]["time"] for i in xs], "-o", color="#c5cbd6", lw=1, ms=4, zorder=1)
    for i, c in enumerate(conds):
        ys = [v["time"] for (p, cc), v in trials.items() if cc == c]
        ax[0].scatter([i] * len(ys), ys, color=col.get(c, "#555"), zorder=2, s=28)
        ax[0].hlines(st.median(ys), i - 0.25, i + 0.25, color=col.get(c, "#555"), lw=3)
    ax[0].set_title("Time to assemble (s), each line = one person")
    bars = ax[1].bar(conds, [r["conditions"][c]["errors"].get("mean", 0) for c in conds],
                     color=[col.get(c, "#555") for c in conds])
    ax[1].bar_label(bars, fmt="%.2f")
    ax[1].set_title("Errors per tray (mean)")
    bars = ax[2].bar(conds, [r["conditions"][c]["tlx"].get("mean", 0) for c in conds],
                     color=[col.get(c, "#555") for c in conds])
    ax[2].bar_label(bars, fmt="%.0f")
    ax[2].set_ylim(0, 100)
    ax[2].set_title("Workload, NASA-TLX (lower = easier)")
    for a in ax:
        a.set_xticks(range(len(conds)))
        a.set_xticklabels([NAMES.get(c, c).split(" - ")[1] for c in conds])
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", default=str(ROOT / "data/sessions/study_summary.csv"))
    ap.add_argument("--tlx", default=str(ROOT / "docs/study/tlx_entry.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/study_results"))
    a = ap.parse_args(argv)
    trials, tlx = load_trials(Path(a.summary)), load_tlx(Path(a.tlx))
    if not trials:
        print("no trials with a participant ID in", a.summary)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = analyse(trials, tlx)
    (out / "results.json").write_text(json.dumps(r, indent=2))
    md = to_markdown(r)
    (out / "results.md").write_text(md)
    chart(trials, tlx, r, out / "results.png")
    print(md)
    print("saved", out / "results.md", out / "results.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
