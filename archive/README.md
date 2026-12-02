# archive

Old code kept for reference. Nothing in the repo imports these files and they are not needed for any
result in the report. They still use the old import paths (`model.GraphAgent` and so on), so they will
not run as they are.

| File | Why it is here |
|---|---|
| `main_agent.py` | Old LangGraph supervisor (was `model/MainAgent.py`). Replaced by calling the three agents directly; `docs/repo_map.md` marks it unused. |
| `judge_agent.py` | Old answer judge used by the supervisor (was `model/JudgeAgent.py`). Unused, same reason. |
| `vector_store_load_check.py` | One-off check that the paper vector store loads (was `tests/test.py`). Not a test, nothing runs it. |
| `fn_triage.py` | Sorted false negatives from `graph_cache_test.py` runs into causes. Archived before the refactor. |
| `graph_cache_test.py` | Early Graph agent cache test (July 2026). Replaced by `scripts/evaluate_agents.py`. |
| `graphgetlivevaluesTest.py` | Manual check of `_get_live_values` in the Graph agent. Archived before the refactor. |
| `graphtestquery.md` | Notes for the early graph query test design. |
| `graphtokentest.py` | Early token count test for the Graph agent. |
| `schema_filter_test.py` | Early test of schema filtering for the Cypher prompt. |
| `test_Schema.py` | Early schema execution benchmark (`bench_exec_*.xlsx` in Results). |
| `test_agent.py` | Early full pipeline evaluation for the old supervisor. |
| `test_graph.py` | Early graph query test runner. |
