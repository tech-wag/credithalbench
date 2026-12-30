# Contributing results and tasks

## Add a model to the leaderboard

1. Fork the repository and add your model to `altcredithalbench/config.py`: a name, provider, model id, price per million tokens, and a `reasoning` setting if the model has one. Keep the 4,096-token output ceiling so results stay comparable.
2. Open `notebooks/AltCreditHalBench_run.ipynb` in Colab and set `RUN_NAME` to something unique, such as `run-<model>-<yyyymmdd>`.
3. Run steps 1-7. Keep the paper's study design (`D1_PER_PROFILE = 15`, `REPEAT_D2_D4 = 0.10`) unless you also report the full set.
4. Run steps 8-9 and copy the run folder into `results/<RUN_NAME>/`: the `results_*.jsonl` files and `d4_cases.jsonl`.
5. Run `python scripts/paper_tables.py results/<RUN_NAME>` and add your row from `tables/readme_table.md` to the README.
6. Open a pull request with the model version, the dates you ran it, and the total cost.

Please do not edit or remove other runs' results. If a provider error or quota stopped part of your run, say so in the pull request; partial rows are marked in the table.

## Report a problem or propose a task

Open an issue. For a new task, describe the underwriting decision it tests, how the answer key is computed without a judge model, and what the pre-processed condition provides.

## Ground rules

- No real consumer data, and no data from your employer.
- Every case must have a deterministic answer key.
- Tests must pass: `python -m pytest -q tests`.
