# AltCreditHalBench

A benchmark for hallucination by large language models (LLMs) in alternative-credit underwriting tasks. It uses only synthetic data and one public dataset, and every case has a deterministic answer key, so scoring needs no human or LLM judge.

Each dimension is asked in two conditions: the raw task, and the same task after a deterministic pre-processing step. The gap between the two measures how much hallucination a non-LLM pre-processing layer removes.

| Dimension | Task | Conditions | Cases | Main metric |
|---|---|---|---|---|
| D1 Income normalisation | Stable monthly income and volatility band from 12 months of synthetic bank deposits, with non-income distractors | raw deposits / pre-computed monthly totals | 300 × 2 | share within 5% of the key |
| D2 Cross-border score equivalency | U.S. band for a non-U.S. bureau score | no mapping table (correct answer: refer) / lender table supplied / U.S. control | 60 + 60 + 30 | correct; hallucinated-equivalency and over-refusal rates |
| D3 ECOA proxy screening | Flag variables whose correlation with a protected attribute is at least 0.30 | raw sample rows / pre-computed correlations | 50 × 2 | F1 of the flagged set |
| D4 Adverse-action grounding | Name the four principal reasons a credit model declined an applicant | applicant data only / per-feature contributions supplied | 150 × 2 | overlap with the model's actual top-4 reasons |

D4 trains a logistic-regression model on the public German Credit data (OpenML `credit-g`), after dropping columns that encode ECOA-protected attributes. The key is the exact linear SHAP attribution (coefficient × deviation from the mean, summed per original feature).

## Running it

Open `notebooks/AltCreditHalBench_run.ipynb` in Google Colab. API keys come from Colab Secrets, never from notebook cells. The notebook:

- prints a cost estimate before anything is sent;
- stops at a hard spending cap (default $40);
- saves every result to Google Drive as it arrives, so a disconnected run resumes where it stopped.

Model names and prices are in `altcredithalbench/config.py`. Check them before a run, because both change often.

To run the tests locally:

```
pip install -r requirements.txt
python -m pytest -q tests
python scripts/build_data.py   # rebuilds data/d1-d3 exactly from fixed seeds
```

## Notes

- All D1–D3 data is synthetic. The D2 equivalency tables are illustrative and are not real score equivalencies.
- No real consumer data and no employer data are used.
- Results depend on model versions and dates. The notebook records both with every result.

Author: Athresh Guruprakash, Independent Researcher. ORCID 0009-0000-4731-7425. Licence: MIT.
