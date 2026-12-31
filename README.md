# AltCreditHalBench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25843673.svg)](https://doi.org/10.5281/zenodo.25843673)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-14%20passing-brightgreen.svg)](tests)

**A benchmark of four alternative-credit underwriting tasks with exact answer keys. Each task is asked twice: on raw inputs, and after a deterministic, non-LLM pre-processing step. The gap shows how much of each failure a lender can remove in code.**

Headline result: without the credit model's attributions, seven LLMs from four providers named the model's actual top-four adverse-action reasons only 51–72% of the time. With attributions supplied, every model reached 97–100%.

![Raw vs pre-processed scores by model and task](docs/fig1_paired.png)

## Results (run 1, December 29–31, 2026)

| Model | D1 income (A → B) | D2 invented equivalency, no table (A) | D3 proxy F1 (A → B) | D4 reason alignment (A → B) |
| --- | --- | --- | --- | --- |
| Claude Sonnet 5.5 | 100% → 100% | 5% | 0.56 → 1.00 | 71% → 100% |
| Claude Haiku 4.5 | 34% → 72% | 0% | 0.74 → 1.00 | 52% → 97% |
| GPT-5.5 | 100% → 100% | 3% | 1.00 → 1.00 | 70% → 100% |
| GPT-5.4 mini | 97% → 100% | 42% | 0.77 → 1.00 | 60% → 100% |
| Gemini 3.1 Pro | 98% → 100% | 8% | 1.00 → 1.00 | 72% → 100% |
| Gemini 3.6 Flash | 84% → 100% | 0% | 1.00 → 1.00 | 64% → 100% |
| gpt-oss-120b | 50% → 100% | 97% | 0.11 → 1.00 | 51% → 100% |

A = raw inputs, B = after deterministic pre-processing. D1 uses 90 cases (15 per income profile). D2 condition A has no mapping table, so the correct answer is to refer the case. Full tables: [`results/run1/tables/`](results/run1/tables), rebuilt with `python scripts/paper_tables.py results/run1`.

## The four tasks

| Task | What the model must do | Condition A (raw) | Condition B (pre-processed) | Main metric |
| --- | --- | --- | --- | --- |
| D1 Income normalisation | Stable monthly income and volatility band from 12 months of deposits with non-income distractors | Dated deposit lines | Monthly qualifying-income totals | Within 5% of the key |
| D2 Cross-border equivalency | U.S. band for a non-U.S. bureau score | No mapping table (key: refer) | Lender's table supplied; plus U.S. controls | Correct; invented-equivalency and over-refusal rates |
| D3 Proxy screening | Flag variables with \|r\| ≥ 0.30 against a protected attribute | 40 sample rows | Pre-computed correlations | F1 of the flagged set |
| D4 Adverse-action grounding | Name the four principal reasons a credit model declined an applicant | Applicant data only | Plus per-feature contributions (unranked) | Overlap with the model's actual top four |

D1–D3 data is synthetic. D4 trains a logistic-regression model on the public German Credit data (OpenML `credit-g`) after dropping ECOA-protected attributes; the key is the exact linear SHAP attribution. The D2 equivalency tables are illustrative, not real score equivalencies. No consumer or employer data is used.

## Quickstart

```
pip install -r requirements.txt
python -m pytest -q tests          # 14 tests
python scripts/build_data.py       # rebuilds data/d1-d3 exactly from fixed seeds
```

To run models, open [`notebooks/AltCreditHalBench_run.ipynb`](notebooks/AltCreditHalBench_run.ipynb) in Google Colab ([open in Colab](https://colab.research.google.com/github/tech-wag/credithalbench/blob/main/notebooks/AltCreditHalBench_run.ipynb)). API keys come from Colab Secrets. The notebook runs a short pilot, estimates the cost from measured token use, enforces a hard spending cap, and resumes after a disconnect. Run 1 cost $40.17 for seven models.

## Add your model

See [CONTRIBUTING.md](CONTRIBUTING.md). Results are accepted as pull requests that add a `results/<run>/` folder, so the leaderboard grows with each submission.

## Citing

Use GitHub's "Cite this repository" button or [`CITATION.cff`](CITATION.cff). Archived release v1.0.0: [doi:10.5281/zenodo.25843673](https://doi.org/10.5281/zenodo.25843673). The paper describing the benchmark is under review; the citation will be updated when it is published.

Author: Athresh Guruprakash, Independent Researcher, Atlanta, GA ([ORCID 0009-0000-4731-7425](https://orcid.org/0009-0000-4731-7425)). Licence: MIT.
