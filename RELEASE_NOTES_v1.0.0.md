# AltCreditHalBench v1.0.0

First archived release, with the complete results of run 1.

## Contents

- Four tasks with deterministic answer keys: D1 income normalisation (300 cases), D2 cross-border equivalency (150), D3 proxy screening (100), D4 adverse-action grounding (300, built from the public German Credit data).
- Colab runner with a pilot, measured cost estimate, hard spending cap and resume after disconnect.
- Run 1 results (`results/run1/`): raw replies from Claude Sonnet 5.5, Claude Haiku 4.5, GPT-5.5, GPT-5.4 mini, Gemini 3.1 Pro, Gemini 3.6 Flash and gpt-oss-120b, December 29-31, 2026. Study design: 90 D1 cases, repeat runs on about 10% of D2-D4 items. Total cost $40.17, including about $5 of calls duplicated when two sessions ran at once and the $0.25 superseded run.
- `scripts/paper_tables.py` rebuilds every results table from the saved replies.

## Changes since v0.1

- Same 4,096-token output ceiling for every model (gpt-oss-120b was first run at 1,024 by mistake; that run is kept in `results/run1/superseded/` and is not used).
- Results loading keeps one result per item when a call was saved twice.
- Pilot-based cost estimates, rate-limit back-off, and one worker for Groq.

## Known limits

- D1-D3 data is synthetic; the D2 equivalency tables are illustrative.
- Reasoning models ran at low effort; some long computations hit the token ceiling and are scored as empty replies.
- Results apply to the model versions and dates recorded with each result.
