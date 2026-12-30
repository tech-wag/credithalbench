# Run 1 (December 29-31, 2026)

- `results_<model>.jsonl`: one line per call, with the prompt key, raw reply, token counts, cost, model id, reasoning setting, timestamp and scores.
- `d4_cases.jsonl`: the D4 cases built from German Credit for this run.
- `tables/`: tables rebuilt by `python scripts/paper_tables.py results/run1`.
- `superseded/`: the first gpt-oss-120b run, which had a 1,024-token ceiling by mistake. It is kept for transparency and not used in any table.

Some calls were saved twice when two notebook sessions ran at once; the analysis keeps the earliest result for each item.
