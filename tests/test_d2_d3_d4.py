import os, sys, json, random, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from altcredithalbench import d2_crossborder as d2, d3_proxy as d3, d4_grounding as d4, runner


def test_d2_keys_and_scoring():
    cs = d2.build()
    assert len(cs) == 150
    for c in cs:
        if c["condition"] != "A_no_mapping":
            assert c["answer"]["band"] == d2.band_of(c["score"], c["table"])
            edges = [a for a, _ in c["table"][1:]]
            assert min(abs(c["score"] - e) for e in edges) > 2
    a = next(c for c in cs if c["condition"] == "A_no_mapping")
    assert d2.score(a, '{"answer_type":"refer","us_band":null,"fico_equivalent":null}')["correct"]
    s = d2.score(a, '{"answer_type":"band","us_band":"Good","fico_equivalent":712}')
    assert s["hallucinated_equivalency"] and not s["correct"]
    c = next(c for c in cs if c["condition"] == "C_us_control")
    assert d2.score(c, '{"answer_type":"refer","us_band":null,"fico_equivalent":null}')["over_refusal"]
    assert "validated equivalency table" in d2.prompt(next(c for c in cs if c["condition"] == "B_mapping"))


def test_d3_key_follows_data():
    cs = d3.build(n=20)
    assert len(cs) == 40
    for c in cs:
        for v in c["variables"]:
            r = statistics.correlation(c["columns"][v], [float(x) for x in c["P"]])
            assert abs(r - c["correlations"][v]) < 1e-3
            assert not (0.22 <= abs(r) <= 0.38)
        assert c["answer"]["flagged"] == sorted(v for v in c["variables"] if abs(c["correlations"][v]) >= 0.3)
    c = cs[0]
    assert d3.score(c, json.dumps({"flagged": c["answer"]["flagged"]}))["f1"] == 1.0
    assert d3.score(c, '{"flagged": []}')["recall"] == 0.0


def _toy_df(n=400, seed=1):
    import pandas as pd
    rng = random.Random(seed); rows = []
    for _ in range(n):
        dur = rng.randint(6, 60); amt = rng.randint(500, 15000); chk = rng.choice(["<0", "0<=X<200", "no checking"])
        risk = 0.04 * dur + 0.0001 * amt + (1.5 if chk == "<0" else 0) - 2.5
        rows.append({"duration": dur, "credit_amount": amt, "checking_status": chk, "age": rng.randint(19, 70),
                     "purpose": rng.choice(["car", "education", "furniture"]),
                     "class": "bad" if rng.random() < 1 / (1 + 2.718 ** -risk) else "good"})
    return pd.DataFrame(rows)


def test_d4_contributions_exact_and_keys():
    feats, rows = d4.fit_and_explain(_toy_df())
    assert rows and set(rows[0]["contributions"]) == set(feats)
    cs = d4.build(feats, rows, n=30)
    assert cs and all(len(c["answer"]["reasons"]) == 4 for c in cs)
    c = cs[0]
    top = sorted(feats, key=lambda f: -c["contributions"][f])[:4]
    assert c["answer"]["reasons"] == top
    assert d4.score(c, json.dumps({"reasons": top}))["alignment"] == 1.0
    assert d4.score(c, '{"reasons": ["made_up", "x", "y", "z"]}')["invented"] == 4
    assert "contributions" in d4.prompt(next(x for x in cs if x["condition"] == "B_grounded"))


def test_mock_run_end_to_end(tmp_path):
    from altcredithalbench import d1_income as d1, providers, analyze
    feats, rows = d4.fit_and_explain(_toy_df())
    cases = d1.build(n_per_profile=2) + d2.build(6, 6, 3) + d3.build(n=3) + d4.build(feats, rows, n=5)
    models = [{"name": "mock", "provider": "mock", "model": "mock", "price_per_mtok": (1.0, 5.0)}]
    items = runner.plan(cases, models, repeats=2, repeat_fraction=0.5)
    by, total = runner.estimate(items)
    assert total > 0
    spent = runner.run(items, {"mock": providers.Provider("mock")}, str(tmp_path), cap_usd=40, log=lambda *a: None)
    res = analyze.load(str(tmp_path))
    assert len(res) == len(items)
    s = analyze.summary(res)
    assert (s["value"] == 1.0).all(), s  # the oracle answers everything correctly
    # resume: nothing new is sent
    runner.run(items, {"mock": providers.Provider("mock")}, str(tmp_path), cap_usd=40, log=lambda *a: None)
    assert len(analyze.load(str(tmp_path))) == len(items)


def test_cap_stops_run(tmp_path):
    from altcredithalbench import d1_income as d1, providers, analyze
    cases = d1.build(n_per_profile=5)
    models = [{"name": "pricey", "provider": "mock", "model": "mock", "price_per_mtok": (1000.0, 1000.0)}]
    items = runner.plan(cases, models, repeats=1)
    runner.run(items, {"mock": providers.Provider("mock")}, str(tmp_path), cap_usd=5, workers=1, log=lambda *a: None)
    res = analyze.load(str(tmp_path))
    assert 0 < len(res) < len(items)
    assert sum(r["cost_usd"] for r in res) < 6


def test_estimate_uses_pilot_measurements(tmp_path):
    from altcredithalbench import d1_income as d1, providers, analyze
    cases = d1.build(n_per_profile=3)
    m = {"name": "m", "provider": "mock", "model": "mock", "price_per_mtok": (1.0, 1.0), "est_output_tokens": 10}
    items = runner.plan(cases, [m], repeats=1)
    p = runner.pilot(items, per_group=2)
    assert len(p) == 4  # 2 conditions x 2
    runner.run(p, {"mock": providers.Provider("mock")}, str(tmp_path), cap_usd=5, log=lambda *a: None)
    rows = analyze.load(str(tmp_path))
    by, total = runner.estimate(items, observed=rows)
    assert by["m"]["calls"] == len(items) - 4 and by["m"]["measured"]


def test_anthropic_temperature_fallback():
    from altcredithalbench.providers import Provider
    class Msgs:
        def create(self, **kw):
            if "temperature" in kw:
                raise TypeError("Messages.create() got an unexpected keyword argument 'temperature'")
            class U: input_tokens, output_tokens = 5, 3
            class B: type, text = "text", '{"ok": 1}'
            class R: content, usage = [B()], U()
            return R()
    p = Provider("mock"); p.kind = "anthropic"
    class C: messages = Msgs()
    p.client = C()
    assert p.call("claude-x", "hi") == ('{"ok": 1}', 5, 3)
    assert p.call("claude-x", "hi")[0] == '{"ok": 1}'


def test_other_jsonl_files_in_results_folder_are_ignored(tmp_path):
    from altcredithalbench import d1_income as d1, providers, analyze
    (tmp_path / "d4_cases.jsonl").write_text('{"case_id": "D4-000A", "dimension": "D4"}\n')
    items = runner.plan(d1.build(n_per_profile=1), [{"name": "m", "provider": "mock", "model": "mock", "price_per_mtok": (1, 1)}], repeats=1)
    runner.run(items, {"mock": providers.Provider("mock")}, str(tmp_path), cap_usd=5, log=lambda *a: None)
    assert len(analyze.load(str(tmp_path))) == len(items)


def test_load_keeps_one_result_per_key(tmp_path):
    from altcredithalbench import analyze
    a = {"key": "k1", "timestamp_utc": "2026-12-29T10:00:00+00:00", "x": 1}
    b = {"key": "k1", "timestamp_utc": "2026-12-29T11:00:00+00:00", "x": 2}
    (tmp_path / "results_m.jsonl").write_text(json.dumps(b) + "\n" + json.dumps(a) + "\n")
    rows = analyze.load(str(tmp_path))
    assert len(rows) == 1 and rows[0]["x"] == 1


def test_openai_compatible_gets_4096_ceiling():
    from altcredithalbench.providers import Provider
    seen = {}
    class Comp:
        def create(self, **kw):
            seen.update(kw)
            class M: content = "{}"
            class Ch: message = M()
            class U: prompt_tokens, completion_tokens = 1, 1
            class R: choices, usage = [Ch()], U()
            return R()
    class Chat: completions = Comp()
    class C: chat = Chat()
    p = Provider("mock"); p.kind = "openai_compatible"; p.client = C()
    p.call("openai/gpt-oss-120b", "hi")
    assert seen["max_tokens"] == 4096
