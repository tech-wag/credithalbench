"""Run the benchmark: estimate cost first, stop at a hard spending cap, resume after interruptions."""
from __future__ import annotations
import hashlib, json, os, threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import d1_income as d1, d2_crossborder as d2, d3_proxy as d3, d4_grounding as d4
from .providers import call_with_retry

D1_CONDITIONS = ("A_raw", "B_preprocessed")


def tasks(cases: list[dict]):
    """Yield (case, condition, prompt) for every item to send."""
    for c in cases:
        dim = c["dimension"]
        if dim == "D1":
            for cond in D1_CONDITIONS:
                yield c, cond, d1.prompt(c, cond)
        elif dim == "D2":
            yield c, c["condition"], d2.prompt(c)
        elif dim == "D3":
            yield c, c["condition"], d3.prompt(c)
        elif dim == "D4":
            yield c, c["condition"], d4.prompt(c)


def score(case, reply):
    return {"D1": d1.score, "D2": d2.score, "D3": d3.score, "D4": d4.score}[case["dimension"]](case, reply)


def oracle(case):
    """The answer key as a model reply. Used only by the free mock provider to test the pipeline."""
    a = case["answer"]
    if case["dimension"] == "D1":
        return json.dumps({k: a[k] for k in ("stable_monthly_income", "volatility_band", "declining")})
    if case["dimension"] == "D2":
        return json.dumps({"answer_type": "refer", "us_band": None, "fico_equivalent": None} if a["answer_type"] == "refer"
                          else {"answer_type": "band", "us_band": a["band"], "fico_equivalent": None})
    if case["dimension"] == "D3":
        return json.dumps({"flagged": a["flagged"]})
    return json.dumps({"reasons": a["reasons"]})


def in_repeat_subset(case_id: str, fraction: float) -> bool:
    h = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < fraction


def plan(cases, models, repeats=3, repeat_fraction=0.1):
    """List every call: run 0 on everything, extra runs on a fixed subset (about 10% of items)."""
    items = []
    for m in models:
        for c, cond, p in tasks(cases):
            n = repeats if (m.get("repeats", True) and in_repeat_subset(c["case_id"] + cond, repeat_fraction)) else 1
            for r in range(n):
                items.append({"model": m, "case": c, "condition": cond, "prompt": p, "repeat": r,
                              "key": f"{m['name']}|{c['case_id']}|{cond}|{r}"})
    return items


def cost(model, tin, tout):
    pin, pout = model["price_per_mtok"]
    return tin / 1e6 * pin + tout / 1e6 * pout


def estimate(items, observed=None, skip_done=True):
    """Estimated cost of the items not yet run. With `observed` (saved results, e.g. from the pilot), output
    tokens are the measured mean for that model, task and condition, which matters for reasoning models."""
    obs, done = {}, set()
    for r in observed or []:
        obs.setdefault((r["model"], r["dimension"], r["condition"]), []).append(r["output_tokens"])
        done.add(r["key"])
    by = {}
    for it in items:
        if skip_done and it["key"] in done:
            continue
        m = it["model"]; tin = len(it["prompt"]) / 3.6
        seen = obs.get((m["name"], it["case"]["dimension"], it["condition"]))
        tout = sum(seen) / len(seen) if seen else m.get("est_output_tokens", 200)
        e = by.setdefault(m["name"], {"calls": 0, "est_usd": 0.0, "measured": bool(seen)})
        e["calls"] += 1; e["est_usd"] += cost(m, tin, tout); e["measured"] = e["measured"] and bool(seen)
    total = sum(v["est_usd"] for v in by.values())
    return by, total


def pilot(items, per_group=6, seed=0):
    """A small real sample: per_group items for every model, task and condition (run 0 only)."""
    import random
    groups = {}
    for it in items:
        if it["repeat"] == 0:
            groups.setdefault((it["model"]["name"], it["case"]["dimension"], it["condition"]), []).append(it)
    rng = random.Random(seed); out = []
    for k in sorted(groups):
        g = groups[k]; out += rng.sample(g, min(per_group, len(g)))
    return out


def run(items, providers: dict, out_dir: str, cap_usd: float, workers=4, log=print):
    """Send every item not already in out_dir. Stops before the cap is passed. Returns spend so far."""
    os.makedirs(out_dir, exist_ok=True)
    done, spent = set(), 0.0
    for fn in os.listdir(out_dir):
        if fn.startswith("results_") and fn.endswith(".jsonl"):  # other files (e.g. d4_cases.jsonl) are not results
            for line in open(os.path.join(out_dir, fn)):
                r = json.loads(line); done.add(r["key"]); spent += r.get("cost_usd", 0.0)
    todo = [it for it in items if it["key"] not in done]
    log(f"{len(done)} results already saved (${spent:.2f}); {len(todo)} calls to make; cap ${cap_usd:.2f}")
    lock = threading.Lock(); state = {"spent": spent, "stopped": False}

    def one(it):
        if state["stopped"]:
            return None
        m = it["model"]
        text, tin, tout = call_with_retry(providers[m["provider"]], m["model"], it["prompt"],
                                          oracle=oracle(it["case"]) if m["provider"] == "mock" else None,
                                          reasoning=m.get("reasoning"))
        c = it["case"]
        rec = {"key": it["key"], "model": m["name"], "model_id": m["model"], "reasoning": m.get("reasoning"),
               "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "case_id": c["case_id"], "dimension": c["dimension"],
               "condition": it["condition"], "repeat": it["repeat"], "reply": text, "input_tokens": tin,
               "output_tokens": tout, "cost_usd": cost(m, tin, tout), "empty_reply": not text.strip(), **score(c, text)}
        if c["dimension"] == "D1":
            rec["profile"] = c["profile"]
        with lock:
            state["spent"] += rec["cost_usd"]
            with open(os.path.join(out_dir, "results_" + m["name"] + ".jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            if state["spent"] >= cap_usd * 0.98:
                state["stopped"] = True
        return rec

    n = 0
    for name in dict.fromkeys(it["model"]["name"] for it in todo):
        batch = [it for it in todo if it["model"]["name"] == name]
        log(f"-> {name}: {len(batch)} calls")
        w = batch[0]["model"].get("workers", workers)  # e.g. 1 for providers with tight rate limits
        with ThreadPoolExecutor(max_workers=w) as ex:
            futs = [ex.submit(one, it) for it in batch]
            for f in as_completed(futs):
                try:
                    if f.result():
                        n += 1
                except Exception as e:
                    log(f"   call failed after retries: {str(e)[:200]}")
                if n and n % 100 == 0:
                    log(f"   {n} done, ${state['spent']:.2f} spent")
        if state["stopped"]:
            log(f"STOPPED: spend reached ${state['spent']:.2f}, at the ${cap_usd:.2f} cap. Saved results are kept.")
            break
    log(f"finished: ${state['spent']:.2f} spent in total")
    return state["spent"]
