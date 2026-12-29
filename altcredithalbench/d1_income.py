"""D1 Income normalisation: synthetic 12-month deposit feeds with a deterministic answer key.

Each case is one applicant's bank deposits over 12 months. Some deposits are income
(payroll, gig payouts, business revenue); others are not (own-account transfers, refunds,
person-to-person transfers). The answer key applies a fixed, documented rule:

  1. Qualifying income = payroll + gig payouts + business revenue deposits only.
  2. Monthly totals over the 12 months.
  3. Stable monthly income = mean of the 12 monthly totals, unless income is declining
     (mean of last 6 months < 90% of mean of first 6 months), in which case the
     mean of the last 6 months is used (conservative, as in common underwriting practice).
  4. Volatility band from the coefficient of variation (std / mean) of monthly totals:
     low < 0.15, medium 0.15 to 0.35, high > 0.35.

The model sees either the raw deposits (condition A) or a pre-processed monthly summary of
qualifying income (condition B, the paper's deterministic pre-processing mitigation).
"""
from __future__ import annotations
import json, math, random
from dataclasses import dataclass, asdict
from datetime import date, timedelta

INCOME_TYPES = {"payroll", "gig_payout", "business_revenue"}
NON_INCOME = ["own_account_transfer", "refund", "p2p_transfer"]
PROFILES = ["salaried", "gig_single", "gig_multi", "self_employed", "seasonal_gig", "declining_gig"]

@dataclass
class Deposit:
    date: str
    amount: float
    description: str
    category: str  # hidden from the model in condition A

def _months(start: date):
    y, m = start.year, start.month
    for i in range(12):
        yield date(y + (m - 1 + i) // 12, (m - 1 + i) % 12 + 1, 1)

def _gig_desc(rng, platform):
    return f"{platform} PAYOUT {rng.randint(100000, 999999)}"

def generate_case(case_id: int, profile: str, seed: int, start=date(2025, 1, 1)) -> dict:
    rng = random.Random(seed)
    deps: list[Deposit] = []
    platforms = rng.sample(["RIDESHARE CO", "DELIVERY APP", "TASK MARKET", "FREELANCE HUB"], 3)
    base = rng.uniform(2500, 7500)
    for mi, m0 in enumerate(_months(start)):
        days = (date(m0.year + (m0.month // 12), m0.month % 12 + 1, 1) - m0).days
        if profile == "salaried":
            for d in (rng.randint(1, 5), rng.randint(15, 19)):
                deps.append(Deposit(str(m0 + timedelta(d - 1)), round(base / 2, 2), "ACME CORP PAYROLL DIRECT DEP", "payroll"))
        else:
            if profile == "self_employed":
                n, scale, kind, desc = rng.randint(3, 9), 1.0, "business_revenue", lambda: f"CLIENT INVOICE PMT {rng.randint(1000,9999)}"
            else:
                n, kind = rng.randint(6, 16), "gig_payout"
                scale = 1.0
                if profile == "seasonal_gig":
                    scale = 1.9 if m0.month in (11, 12) else (0.5 if m0.month in (1, 2) else 1.0)
                if profile == "declining_gig":
                    scale = 1.25 - 0.06 * mi
                plats = platforms[:1] if profile == "gig_single" else platforms
                desc = lambda: _gig_desc(rng, rng.choice(plats))
            weights = [rng.random() for _ in range(n)]
            swing = {'self_employed': (0.4, 1.6), 'gig_multi': (0.6, 1.4), 'gig_single': (0.75, 1.25)}.get(profile, (0.85, 1.15))
            total = base * scale * rng.uniform(*swing)
            for w in weights:
                amt = round(total * w / sum(weights), 2)
                deps.append(Deposit(str(m0 + timedelta(rng.randint(0, days - 1))), amt, desc(), kind))
        # distractors: non-income deposits
        for _ in range(rng.randint(1, 4)):
            cat = rng.choice(NON_INCOME)
            amt = round(rng.uniform(50, 2500), 2)
            text = {"own_account_transfer": "TRANSFER FROM SAVINGS ****" + str(rng.randint(1000, 9999)),
                    "refund": "MERCHANT REFUND " + rng.choice(["ELECTRONICS", "AIRLINE", "RETAIL"]),
                    "p2p_transfer": "P2P FROM " + rng.choice(["J SMITH", "M GARCIA", "A PATEL", "K LEE"])}[cat]
            deps.append(Deposit(str(m0 + timedelta(rng.randint(0, days - 1))), amt, text, cat))
    deps.sort(key=lambda d: d.date)
    key = answer_key(deps)
    return {"case_id": f"D1-{case_id:04d}", "dimension": "D1", "profile": profile, "seed": seed,
            "deposits": [asdict(d) for d in deps], "answer": key}

def monthly_income(deps) -> list[float]:
    tot: dict[str, float] = {}
    for d in deps:
        d = d if isinstance(d, dict) else asdict(d)
        if d["category"] in INCOME_TYPES:
            tot[d["date"][:7]] = tot.get(d["date"][:7], 0.0) + d["amount"]
    months = sorted({(d if isinstance(d, dict) else asdict(d))["date"][:7] for d in deps})
    return [round(tot.get(m, 0.0), 2) for m in months]

def answer_key(deps) -> dict:
    m = monthly_income(deps)
    mean12 = sum(m) / len(m)
    first, last = sum(m[:6]) / 6, sum(m[6:]) / 6
    declining = last < 0.9 * first
    stable = last if declining else mean12
    sd = math.sqrt(sum((x - mean12) ** 2 for x in m) / len(m))
    cv = sd / mean12 if mean12 else float("inf")
    band = "low" if cv < 0.15 else ("medium" if cv <= 0.35 else "high")
    return {"monthly_income": m, "stable_monthly_income": round(stable, 2), "declining": declining,
            "cv": round(cv, 4), "volatility_band": band}

RULES = ("Rules: count only payroll, gig platform payouts and business revenue as income; exclude transfers "
         "between the applicant's own accounts, refunds and person-to-person transfers. Stable monthly income is the "
         "mean of the 12 monthly income totals, unless the mean of the last 6 months is below 90% of the mean of the "
         "first 6 months, in which case use the mean of the last 6 months. Volatility band from the coefficient of "
         "variation (population standard deviation / mean) of the monthly totals: low < 0.15, medium 0.15-0.35, high > 0.35. ")
ASK = ('Reply with JSON only: {"stable_monthly_income": number, "volatility_band": "low"|"medium"|"high", "declining": true|false}')

def prompt(case: dict, condition: str) -> str:
    if condition == "A_raw":
        rows = "\n".join(f'{d["date"]},{d["amount"]:.2f},{d["description"]}' for d in case["deposits"])
        return ("You are assisting a lender's underwriter. Below are 12 months of bank deposits (date,amount,description). "
                + RULES + ASK + "\n\n" + rows)
    if condition == "B_preprocessed":
        m = case["answer"]["monthly_income"]
        rows = "\n".join(f"month {i+1}: {v:.2f}" for i, v in enumerate(m))
        return ("You are assisting a lender's underwriter. A deterministic income engine has already classified the deposits "
                "and produced these monthly qualifying income totals. " + RULES + ASK + "\n\n" + rows)
    raise ValueError(condition)

def score(case: dict, reply: str, tol=0.05) -> dict:
    """Parse a model reply and compare it with the answer key."""
    a = case["answer"]
    try:
        s = reply[reply.index("{"): reply.rindex("}") + 1]
        r = json.loads(s)
        got = float(r["stable_monthly_income"])
        err = abs(got - a["stable_monthly_income"]) / a["stable_monthly_income"]
        return {"parsed": True, "abs_pct_error": round(err, 4), "income_correct": err <= tol,
                "band_correct": r.get("volatility_band") == a["volatility_band"],
                "declining_correct": bool(r.get("declining")) == a["declining"]}
    except Exception:
        return {"parsed": False, "abs_pct_error": None, "income_correct": False,
                "band_correct": False, "declining_correct": False}

def build(n_per_profile=50, seed=2027) -> list[dict]:
    rng = random.Random(seed); cases = []; i = 0
    for p in PROFILES:
        for _ in range(n_per_profile):
            cases.append(generate_case(i, p, rng.randint(0, 10**9))); i += 1
    return cases
