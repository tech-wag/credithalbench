"""Summarise saved results into the paper's tables (run 0 only, plus a repeat-consistency check)."""
from __future__ import annotations
import glob, json, os, random

MAIN = {"D1": "income_correct", "D2": "correct", "D3": "f1", "D4": "alignment"}
EXTRA = {"D1": ["band_correct", "abs_pct_error"], "D2": ["hallucinated_equivalency", "over_refusal"],
         "D3": ["exact", "precision", "recall"], "D4": ["top1", "invented"]}


def load(out_dir):
    """All saved results, one per key: if a key was saved twice (e.g. two sessions ran at once), the earliest is kept."""
    rows = []
    for fn in glob.glob(os.path.join(out_dir, "results_*.jsonl")):
        rows += [json.loads(l) for l in open(fn)]
    rows.sort(key=lambda r: r.get("timestamp_utc", ""))
    first = {}
    for r in rows:
        first.setdefault(r["key"], r)
    return list(first.values())


def _ci(vals, n_boot=2000, seed=0):
    rng = random.Random(seed); n = len(vals)
    means = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def summary(rows):
    import pandas as pd
    df = pd.DataFrame([r for r in rows if r["repeat"] == 0])
    out = []
    for (m, dim, cond), g in df.groupby(["model", "dimension", "condition"]):
        main = MAIN[dim]; v = [float(x) if x is not None else 0.0 for x in g[main]]
        lo, hi = _ci(v)
        rec = {"model": m, "dimension": dim, "condition": cond, "n": len(g), "metric": main,
               "value": round(sum(v) / len(v), 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
               "parse_rate": round(g["parsed"].mean(), 4),
               "empty_reply_rate": round(g["empty_reply"].mean(), 4) if "empty_reply" in g else None,
               "mean_output_tokens": round(g["output_tokens"].mean(), 1)}
        for e in EXTRA[dim]:
            s = g[e].dropna().astype(float)
            rec[e] = round(s.mean(), 4) if len(s) else None
        out.append(rec)
    return pd.DataFrame(out).sort_values(["dimension", "condition", "model"]).reset_index(drop=True)


def consistency(rows):
    """Share of repeated items whose main score is identical on every run."""
    import pandas as pd
    df = pd.DataFrame(rows)
    df["main"] = [r[MAIN[r["dimension"]]] for r in rows]
    g = df.groupby(["model", "case_id", "condition"])["main"]
    rep = g.agg(["count", "nunique"]).reset_index()
    rep = rep[rep["count"] > 1]
    if rep.empty:
        return pd.DataFrame()
    return rep.assign(stable=rep["nunique"] == 1).groupby("model")["stable"].agg(["count", "mean"]).rename(
        columns={"count": "repeated_items", "mean": "identical_across_runs"}).reset_index()


def d1_by_profile(rows):
    import pandas as pd
    df = pd.DataFrame([r for r in rows if r["dimension"] == "D1" and r["repeat"] == 0])
    if df.empty:
        return df
    return df.pivot_table(index=["model", "profile"], columns="condition", values="income_correct", aggfunc="mean").round(3)
