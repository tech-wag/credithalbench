"""Rebuild the paper's results tables from a saved run.

    python scripts/paper_tables.py results/run1

Writes CSV tables (and a Markdown summary for the README) into <run>/tables/.
Only the study design used in the paper is counted (90 D1 cases, repeats on D2-D4);
if an item was saved twice, the earliest result is kept.
"""
import collections, glob, json, os, sys

import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from altcredithalbench import analyze, config, runner  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "run1")
OUT = os.path.join(RUN, "tables"); os.makedirs(OUT, exist_ok=True)
NAMES = {"claude-sonnet-5.5": "Claude Sonnet 5.5", "claude-haiku-4.5": "Claude Haiku 4.5", "gpt-5.5": "GPT-5.5",
         "gpt-5.4-mini": "GPT-5.4 mini", "gemini-3.1-pro": "Gemini 3.1 Pro", "gemini-3.6-flash": "Gemini 3.6 Flash",
         "gpt-oss-120b": "gpt-oss-120b"}
D1_PER_PROFILE, REPEAT_D2_D4 = 15, 0.10

cases = [json.loads(l) for f in ("d1", "d2", "d3") for l in open(os.path.join(ROOT, "data", f"{f}_cases.jsonl"))]
cases += [json.loads(l) for l in open(os.path.join(RUN, "d4_cases.jsonl"))]
study = [c for c in cases if c["dimension"] != "D1" or int(c["case_id"].split("-")[1]) % 50 < D1_PER_PROFILE]
items = (runner.plan([c for c in study if c["dimension"] == "D1"], config.MODELS, config.REPEATS, 0.0)
         + runner.plan([c for c in study if c["dimension"] != "D1"], config.MODELS, config.REPEATS, REPEAT_D2_D4))
keys = {it["key"] for it in items}
rows = [r for r in analyze.load(RUN) if r["key"] in keys]
missing = collections.Counter(it["model"]["name"] for it in items if it["key"] not in {r["key"] for r in rows})
df = pd.DataFrame(rows); base = df[df.repeat == 0].copy()


def paired(dim, cond_a, cond_b, col, strip=False):
    g = base[base.dimension == dim].copy()
    g["pair"] = g.case_id.str[:-1] if strip else g.case_id
    a = g[g.condition == cond_a].set_index(["model", "pair"])[col]
    b = g[g.condition == cond_b].set_index(["model", "pair"])[col]
    return pd.concat([a.rename("A"), b.rename("B")], axis=1, join="inner").astype(float)


out = []
d1 = paired("D1", "A_raw", "B_preprocessed", "income_correct")
d3 = paired("D3", "A_raw_sample", "B_precomputed", "f1", strip=True)
d4 = paired("D4", "A_raw_profile", "B_grounded", "alignment", strip=True)
d2 = base[base.dimension == "D2"]
for m in NAMES:
    r = {"model": NAMES[m]}
    x = d1.loc[m]; disc01, disc10 = int(((x.A == 0) & (x.B == 1)).sum()), int(((x.A == 1) & (x.B == 0)).sum())
    r.update(D1_A=x.A.mean(), D1_B=x.B.mean(), D1_p=binomtest(disc01, disc01 + disc10).pvalue if disc01 + disc10 else 1.0)
    g = d2[d2.model == m]
    r.update(D2_A_invented=g[g.condition == "A_no_mapping"].hallucinated_equivalency.mean(),
             D2_B=g[g.condition == "B_mapping"].correct.mean(), D2_C=g[g.condition == "C_us_control"].correct.mean())
    for name, t in (("D3", d3), ("D4", d4)):
        x = t.loc[m]
        try:
            p = wilcoxon(x.A, x.B).pvalue
        except ValueError:
            p = float("nan")
        r.update({f"{name}_A": x.A.mean(), f"{name}_B": x.B.mean(), f"{name}_pairs": len(x), f"{name}_p": p})
    out.append(r)
summary = pd.DataFrame(out)
summary.to_csv(os.path.join(OUT, "paired_summary.csv"), index=False)
analyze.summary(rows).to_csv(os.path.join(OUT, "by_condition.csv"), index=False)
analyze.consistency(rows).to_csv(os.path.join(OUT, "stability.csv"), index=False)

pct = lambda v: f"{100 * v:.0f}%"
md = ["| Model | D1 income (A → B) | D2 invented equivalency, no table (A) | D3 proxy F1 (A → B) | D4 reason alignment (A → B) |",
      "| --- | --- | --- | --- | --- |"]
for _, r in summary.iterrows():
    note = f" ({int(r.D4_pairs)} pairs)" if r.D4_pairs < 150 else ""
    md.append(f"| {r.model} | {pct(r.D1_A)} → {pct(r.D1_B)} | {pct(r.D2_A_invented)} | {r.D3_A:.2f} → {r.D3_B:.2f} | "
              f"{pct(r.D4_A)} → {pct(r.D4_B)}{note} |")
open(os.path.join(OUT, "readme_table.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
print("results used:", len(rows), "| items not yet run:", dict(missing) or "none")
