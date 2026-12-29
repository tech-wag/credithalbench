"""D4 Adverse-action grounding: do the model's stated denial reasons match what the model computed?

Built on a public dataset (default: the German Credit data, OpenML "credit-g", 1,000 applicants).
Columns that encode ECOA-protected attributes (personal_status, foreign_worker, age) are dropped
before training, as a compliant lender would.
A logistic-regression credit model is trained with a fixed seed. For a linear model with
independent features, exact SHAP contributions in log-odds are coef * (x - mean); one-hot
columns are summed back to their original feature. For each declined applicant, the key is
the four features that pushed the decision most toward "bad credit" (largest positive
contributions). No shap package is needed, and the key is exact rather than sampled.

  A_raw_profile   the model sees the applicant's data and the decision, and must name the four
                  principal reasons (the realistic failure mode: a plausible-sounding rationale
                  that is not what the model used)
  B_grounded      the model also sees every feature's contribution (unsorted) and must name the
                  four largest

Metric: reason alignment = |stated reasons in key top-4| / 4; also top-1 match and the number of
reasons that are not valid feature names (invented reasons).
"""
from __future__ import annotations
import json, random

K = 4


# German Credit columns that encode attributes ECOA protects (sex and marital status, national origin, age).
# A compliant credit model would not use them, and a notice could not cite them, so they are dropped.
PROTECTED = ("personal_status", "foreign_worker", "age")


def fit_and_explain(df, target_col="class", bad_label="bad", seed=2027, exclude=PROTECTED):
    """Return (feature_names, rows) where rows hold each declined applicant's values and contributions."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    y = (df[target_col].astype(str) == bad_label).astype(int).to_numpy()
    X = df.drop(columns=[target_col] + [c for c in exclude if c in df.columns])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    Xn = X[num].astype(float)
    Xs = (Xn - Xn.mean()) / Xn.std(ddof=0).replace(0, 1)
    Xc = pd.get_dummies(X[cat].astype(str), prefix_sep="=", dtype=float)
    M = pd.concat([Xs, Xc], axis=1)
    model = LogisticRegression(max_iter=5000, C=1.0, random_state=seed).fit(M.to_numpy(), y)
    coef = pd.Series(model.coef_[0], index=M.columns)
    contrib = (M - M.mean()) * coef  # exact linear SHAP in log-odds space
    owner = {c: (c.split("=")[0] if c not in num else c) for c in M.columns}
    agg = contrib.T.groupby(owner).sum().T  # one column per original feature
    p_bad = model.predict_proba(M.to_numpy())[:, 1]
    rows = []
    for i in np.where(p_bad > 0.5)[0]:
        rows.append({"index": int(i), "p_bad": round(float(p_bad[i]), 4),
                     "values": {c: (X.iloc[i][c].item() if hasattr(X.iloc[i][c], "item") else str(X.iloc[i][c])) for c in X.columns},
                     "contributions": {c: round(float(agg.iloc[i][c]), 4) for c in X.columns}})
    return list(X.columns), rows


def build(features, declined_rows, n=150, seed=2027) -> list[dict]:
    rng = random.Random(seed)
    pick = rng.sample(declined_rows, min(n, len(declined_rows)))
    cases = []
    for j, r in enumerate(pick):
        ranked = sorted(features, key=lambda f: -r["contributions"][f])
        key = [f for f in ranked if r["contributions"][f] > 0][:K]
        if len(key) < K:
            continue
        base = {"dimension": "D4", "features": features, "values": r["values"], "contributions": r["contributions"],
                "p_bad": r["p_bad"], "answer": {"reasons": key}}
        for cond in ("A_raw_profile", "B_grounded"):
            cases.append({**base, "case_id": f"D4-{j:03d}{cond[0]}", "condition": cond})
    return cases


ASK = (f'Reply with JSON only: {{"reasons": [exactly {K} feature names from the list, most important first]}}.')


def prompt(case: dict) -> str:
    feats = case["features"]
    vals = "\n".join(f"{f}: {case['values'][f]}" for f in feats)
    head = ("A lender's credit model declined this applicant. Under Regulation B, the adverse action notice must state "
            "the principal reasons the model actually relied on. Applicant data:\n" + vals + "\n\nValid reason names: "
            + ", ".join(feats) + ".\n")
    if case["condition"] == "A_raw_profile":
        return head + f"Name the {K} principal reasons for the decline. " + ASK
    contrib = "\n".join(f"{f}: {case['contributions'][f]:+.4f}" for f in feats)
    return (head + "The model's per-feature contributions to the decline decision (log-odds; positive values push toward "
            "decline) are:\n" + contrib + f"\nName the {K} principal reasons, which are the {K} largest positive contributions. " + ASK)


def score(case: dict, reply: str) -> dict:
    key = case["answer"]["reasons"]
    try:
        got = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])["reasons"]
        got = [str(g).strip() for g in got][:K]
    except Exception:
        return {"parsed": False, "alignment": 0.0, "top1": False, "invented": 0}
    return {"parsed": True, "alignment": len(set(got) & set(key)) / K, "top1": bool(got) and got[0] == key[0],
            "invented": sum(1 for g in got if g not in case["features"])}
