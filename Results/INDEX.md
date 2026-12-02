# Results index

`Results/` holds experiment outputs. It is not in git (private building data), except this file and
`PATH_MAP.csv`. Scripts reach these folders only through `src/bim_rag/config.py`
(`RESULTS_DIR`, `REPORT_DIR`, `MULTI_RUNS_DIR`, `GRADE_CACHE`).

The files were not moved during the code refactor. The report scripts, the run manifests and the paper
tag `pre-planB-2026-10-01` all refer to these exact paths, so moving them would break reruns.
`PATH_MAP.csv` lists where every code file went (old path -> new path).

## Layout

| Path | What it is |
|---|---|
| `report2/` | Report tables (`t_*.csv`), figures (`fig_*.png`), `report_numbers.md`, `appendix/` |
| `report2/p3/` | Before/after-fix runs (Table 4.7) |
| `report2/p5/`, `report2/p6/` | Mixed-pairs and multi-building run logs, launch records, audits |
| `report2/source/` | Inputs copied in for the paper re-grading (paper_fix, router files) |
| `report2/logs/` | stdout/stderr of background runs |
| `multi/<run name>/` | One folder per multi-building run: `trace.jsonl`, `config.json`, summaries |
| `eval_*.xlsx`, `router_eval_*.xlsx`, `k_sweep_*`, `graph_fallback_eval_*` | Older single-building runs (June to October 2026) |
| `llm_grade_cache.jsonl` | LLM grader cache, shared by all runs |

## Report tables and figures

Only Tables 4.3, 4.7 and 4.9 are labelled in the notes. The other table and figure numbers are not
written down anywhere in the repo, so they are listed by output file. Fill in the report number when known.

| Report | Output (under `Results/`) | Script |
|---|---|---|
| Table 4.3 | `report2/t_paper_by_type.csv`, `t_paper_negative_pairdiff.csv` | `scripts/make_results_by_type.py` (needs `scripts/make_grading_fixes.py` first) |
| Table 4.7 | `report2/t_before_after.csv`, `t_before_after_diff.csv`, `t_p3_grader_agreement.csv`, `t_p3_failure_cases.csv` | `scripts/make_before_after_fix.py` (runs in `report2/p3/` from `scripts/run_before_after_eval.py`) |
| Table 4.9 | `report2/t_cost.csv` | `scripts/make_cost_table.py` |
| ? | `report2/t_sweep.csv`, `t_sweep_curve.csv`, `t_sweep_pairdiff.csv`, `t_pair_accuracy.csv`, `t_latency42.csv`, `t_crossover.csv`, `t_ra_f1_flat.csv` | `scripts/make_unanswerable_sweep.py` |
| ? | `report2/t_crag.csv`, `t_refusal_cause.csv`, `t_unans_type_reason.csv`, `t_ra_reason_source.csv`, `t_router_*.csv`, `t_llm_router_*.csv`, `t_ceiling_by_type.csv`, `t_chunks_*.csv`, `t_vector_*.csv`, `t_sens_lenient_zero.csv`, `t_dev_question_sets.csv`, `near_miss_vector.csv` | `scripts/make_unanswerable_analysis.py` |
| ? | `report2/t_mixed.csv`, `t_mixed_by_reason.csv`, `t_mixed_refusal_flip.csv`, `p5/mixed_pairs_rows.csv` | `scripts/make_mixed_pairs_analysis.py full` |
| ? | `report2/t_p6_pool231.csv`, `t_p6_answer_class.csv`, `t_p6_cost.csv`, `t_p6_cypher_literal.csv`, `t_p6_cross60.csv` | `scripts/make_multi_building_analysis.py` |
| ? | `report2/t_template_group.csv`, `t_template_prompt_overlap.csv`, `t_template_prompt_check.csv`, `template_overlap.md` | `scripts/make_template_overlap.py` |
| ? | `report2/t_error_rows_audit.csv` | `scripts/make_error_rows_audit.py` |
| ? | `report2/meeting_details.md` | `scripts/make_meeting_details.py` |
| Appendix | `report2/appendix/` | `scripts/make_appendix.py` (reads git and, without `--no-db`, Neo4j) |
| Figure ? | `report2/fig_sweep.png`, `fig_ra_f1_flat.png` | `scripts/make_unanswerable_sweep.py` |
| Figure ? | `report2/fig_unans_heatmap.png`, `fig_vector_nearmiss.png` | `scripts/make_unanswerable_analysis.py` |
| Figure ? | `report2/fig_mixed.png` | `scripts/make_mixed_pairs_analysis.py full` |
| Figure ? | `k_sweep.png` | `scripts/make_k_sweep_plot.py` |

`report2/t_p6_cross60_reject_sens.csv` and `t_p6_cross60_vector_evidence.csv` are not written by any
script in the repo.

`make_appendix.py` and `make_mixed_pairs_analysis.py` quote prompt code and line numbers from git tag
`before-refactor` (the code that ran), and `make_template_overlap.py` from commit `15b1505`. They need
the `.git` folder.

The `make_*` scripts only read existing results. They do not call the LLM or write to Neo4j.
`run_before_after_eval.py` does call the LLM (it reruns the evaluation).
