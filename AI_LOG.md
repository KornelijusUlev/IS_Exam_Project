# AI use log

Tool: Claude (Anthropic), used through the Claude app with a cloud workspace.
Rule: an AI suggestion is never evidence. A change is accepted only after an executed check
(tests in `tests/`, printed intermediate counts, or a recomputation).

| Date | Request | AI output | Decision | Check / evidence |
|---|---|---|---|---|
| 2026-12 (colloquium) | Literature search, plan wording | Candidate papers, summaries, MCC example | Accepted after correction | MCC example had Σt² = 11,050 instead of 11,150; recomputed with scikit-learn (0.813) |
| 2026-12 (colloquium) | Reference for Gad et al. IJACSA 2022 | Listed three authors | Corrected | DOI record lists four authors |
| 2026-12-15 | Review the colloquium plan before implementation | Flagged: W1 numbers differ from Section 3 (0.907/0.937/0.018 vs 0.911/0.939/0.019); no rule for final refit rounds; no "inconclusive" H1 outcome | Accepted: refit rule added (P4), H1 verdict has three outcomes | `report.py` H1 block |
| 2026-12-15 | Implement plan as modules M1–M8 | `src/`, `tests/`, `Makefile` | Accepted after fixes below | `make test-models` |
| 2026-12-15 | Planned split StratifiedGroupKFold(5, shuffle=True, 2026) | Test fold with 2 of 20,000 scanning rows | **Rejected (E1)** | per-fold class counts printed before modelling; replaced by greedy grouped split, asserted in `split.py` |
| 2026-12-15 | Tuning sample | Whole-group sampling: inner folds with 1,263 vs 11,734 normal rows | **Rejected (E2)** | fold counts in `artifacts/split_counts.csv`; now 20% of rows of every group |
| 2026-12-15 | `bin_dst_port` for ablation C3 | Called `.fillna` on a NumPy array | **Corrected (E3)** | `tests/test_units.py::test_bin_dst_port` failed, then passed |
| 2026-12-15 | Error analysis | `report.py` loaded `test_idx.npy` (breaks L2) | **Corrected (E4)** | `tests/test_split.py::test_L2_only_evaluate_final_reads_test_indices` |
| 2026-12-15 | S3 wrapper selection | Passed `ids=None` to the scoring helper | **Corrected (E5)** | crash on first `tune.py S3` run |
| 2026-12-15 | Overfit test T3 | Used `np.isin` on object arrays (ran > 10 min) | **Corrected** (performance) | profiled; replaced by `pandas.Series.isin` (0.1 s) |
| 2026-12-15 | Leakage/determinism tests L3, T5, L4 | Took the first rows of a fold; the file is sorted by class, so all were normal (T5 passed trivially, L3 crashed) | **Corrected (E6)** | L3 failure; tests now sample random rows and assert 10 classes |
| 2026-12-15 | Interpret S1 result | — | Check T4 failed (acc 0.561 vs 0.978); post-hoc S1-raw diagnostic added and labelled as such | `src/s1_raw_diagnostic.py`, `reports/tables/T4_s1_raw_diagnostic.csv` |
| 2026-12-15 | Facts about the data file | Public repositories state 211,043 rows | **Not used** | recount: 461,043 rows (test D1) |