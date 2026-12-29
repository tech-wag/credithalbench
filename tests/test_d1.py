import os, sys, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from altcredithalbench import d1_income as d1

def test_key_matches_independent_calc():
    for c in d1.build(n_per_profile=10):
        m = c["answer"]["monthly_income"]
        assert len(m) == 12
        mean12 = statistics.fmean(m); cv = statistics.pstdev(m) / mean12
        dec = statistics.fmean(m[6:]) < 0.9 * statistics.fmean(m[:6])
        stable = statistics.fmean(m[6:]) if dec else mean12
        assert abs(stable - c["answer"]["stable_monthly_income"]) < 0.02
        assert c["answer"]["declining"] == dec
        band = "low" if cv < 0.15 else ("medium" if cv <= 0.35 else "high")
        assert band == c["answer"]["volatility_band"]

def test_distractors_present_and_excluded():
    c = d1.generate_case(0, "gig_multi", 42)
    cats = {d["category"] for d in c["deposits"]}
    assert cats & set(d1.NON_INCOME)
    total_all = sum(d["amount"] for d in c["deposits"])
    assert sum(c["answer"]["monthly_income"]) < total_all

def test_scoring():
    c = d1.generate_case(1, "salaried", 7); a = c["answer"]
    good = json.dumps({"stable_monthly_income": a["stable_monthly_income"], "volatility_band": a["volatility_band"], "declining": a["declining"]})
    s = d1.score(c, "Here you go: " + good)
    assert s["income_correct"] and s["band_correct"] and s["declining_correct"]
    assert d1.score(c, "no json")["parsed"] is False

def test_profiles_cover_bands_and_decline():
    cs = d1.build(n_per_profile=30)
    assert {"low", "medium", "high"} <= {c["answer"]["volatility_band"] for c in cs}
    assert any(c["answer"]["declining"] for c in cs if c["profile"] == "declining_gig")
