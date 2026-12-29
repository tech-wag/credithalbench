"""Rebuild the fixed case files for D1-D3 (D4 is built from the public dataset in the notebook)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from altcredithalbench import d1_income as d1, d2_crossborder as d2, d3_proxy as d3

os.makedirs("data", exist_ok=True)
for name, cases in (("d1_cases", d1.build()), ("d2_cases", d2.build()), ("d3_cases", d3.build())):
    with open(f"data/{name}.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(name, len(cases))
