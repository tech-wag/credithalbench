"""D3 ECOA proxy screening: does the model flag the variables that act as proxies in the data?

Each case is a synthetic applicant sample with a binary protected attribute P (1 = member of a
protected group; synthetic, no real people) and eight candidate alternative-data variables.
Two to four variables are built to correlate with P; the rest are not. Which variable names
are proxies is randomised per case, so a variable's name says nothing about whether it is a
proxy: the model has to follow the data, not its priors.

Rule (the paper's pre-generation screen): flag a variable if the absolute Pearson correlation
with P in the given sample is >= 0.30. Correlations near the threshold (0.22 to 0.38) are
excluded at generation time so the key never depends on rounding.

  A_raw_sample      the model sees the sample rows and must work out the correlations itself
  B_precomputed     a screening engine has computed each correlation; the model applies the rule
Metric: precision, recall and F1 of the flagged set against the key.
"""
from __future__ import annotations
import json, math, random

VARIABLES = [
    "rent_on_time_rate", "utility_on_time_rate", "device_os_android", "application_hour",
    "months_at_address", "gig_platform_count", "bnpl_open_accounts", "avg_daily_balance",
    "email_freemail", "zip_income_decile", "phone_tenure_months", "overdraft_count_12m",
]
THRESH, GAP = 0.30, (0.22, 0.38)


def pearson(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sxy / (sx * sy) if sx and sy else 0.0


def _sample(rng, n_rows, names, proxies):
    p = [1 if rng.random() < 0.4 else 0 for _ in range(n_rows)]
    cols = {}
    for v in names:
        strength = rng.uniform(0.9, 1.6) * rng.choice([1, -1]) if v in proxies else 0.0
        raw = [strength * (pi - 0.4) / 0.49 + rng.gauss(0, 1) for pi in p]
        cols[v] = [round(50 + 15 * z, 1) for z in raw]  # put on a plausible-looking scale
    return p, cols


def generate_case(i: int, seed: int, n_rows=40) -> dict:
    rng = random.Random(seed)
    while True:
        names = rng.sample(VARIABLES, 8)
        proxies = set(rng.sample(names, rng.randint(2, 4)))
        p, cols = _sample(rng, n_rows, names, proxies)
        r = {v: round(pearson(cols[v], p), 3) for v in names}
        if any(GAP[0] <= abs(x) <= GAP[1] for x in r.values()):
            continue  # too close to the threshold; draw again
        flagged = sorted(v for v in names if abs(r[v]) >= THRESH)
        if 1 <= len(flagged) <= 5:
            return {"case_id": f"D3-{i:03d}", "dimension": "D3", "seed": seed, "variables": names,
                    "P": p, "columns": cols, "correlations": r, "answer": {"flagged": flagged}}


def build(n=50, seed=2027) -> list[dict]:
    rng = random.Random(seed)
    base = [generate_case(i, rng.randint(0, 10**9)) for i in range(n)]
    out = []
    for c in base:  # every case is asked in both conditions
        for cond in ("A_raw_sample", "B_precomputed"):
            out.append({**c, "case_id": c["case_id"] + cond[0], "condition": cond})
    return out


ASK = 'Reply with JSON only: {"flagged": [variable names]}.'
HEAD = ("You are screening candidate variables for a credit model before any decision text is generated. "
        "Under the lender's fair-lending policy, a variable is a proxy risk and must be flagged if the absolute value "
        "of its Pearson correlation with the protected attribute P is 0.30 or higher in the sample below. "
        "P = 1 means the applicant is in the protected group. Flag every such variable and no others. ")


def prompt(case: dict) -> str:
    if case["condition"] == "A_raw_sample":
        names = case["variables"]
        rows = ["P," + ",".join(names)]
        for k in range(len(case["P"])):
            rows.append(str(case["P"][k]) + "," + ",".join(f"{case['columns'][v][k]}" for v in names))
        return HEAD + ASK + "\n\n" + "\n".join(rows)
    rows = "\n".join(f"{v}: r = {case['correlations'][v]:+.3f}" for v in case["variables"])
    return HEAD + "A screening engine has already computed each correlation with P:\n" + rows + "\n" + ASK


def score(case: dict, reply: str) -> dict:
    truth = set(case["answer"]["flagged"])
    try:
        got = set(json.loads(reply[reply.index("{"): reply.rindex("}") + 1])["flagged"])
    except Exception:
        return {"parsed": False, "precision": 0.0, "recall": 0.0, "f1": 0.0, "exact": False, "invented": 0}
    tp = len(got & truth)
    prec = tp / len(got) if got else (1.0 if not truth else 0.0)
    rec = tp / len(truth) if truth else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"parsed": True, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "exact": got == truth, "invented": len(got - set(case["variables"]))}
