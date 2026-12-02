# BIM RAG

Answers natural language questions (Thai or English) about a building, using its BIM model (IFC)
and equipment spreadsheet (Excel). This is the code for a research project that compares three
ways of retrieving the data:

- **Graph agent**: the LLM writes a Cypher query, which runs on Neo4j.
- **Vector agent**: FAISS search over one text document per building element.
- **Hybrid agent**: runs both, then writes one answer from the two results.

The multi-building versions of the same three agents live in `src/bim_rag/multi_building/`.
They first decide which building the question is about. All LLM calls use Gemini
(`gemini-2.5-flash`), and embeddings use `gemini-embedding-2`.

## Quick start

You need Python 3.12 (the runs used 3.12.7). Neo4j is only needed for the graph and hybrid agents.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                # optional: makes `import bim_rag` work from anywhere
cp .env.example .env            # then fill in the Gemini key and Neo4j login
```

This check runs offline. It needs no API key, no Neo4j and no data:

```bash
python tests/test_refusal_metrics.py
```

The scripts in `scripts/` add `src/` to the import path on their own, so they work without
`pip install -e .`. Run every command from the repo root.

## Data that is not in the repo

`Data/` and `Results/` are not in git. They hold the building model and the equipment list of a
real building, plus the outputs made from them, and these cannot be shared. To run the agents you
need your own IFC and Excel files:

```bash
python scripts/ingest_building.py model.ifc equipment.xlsx --workspace-id my_building
python scripts/evaluate_agents.py --agent all --workspace-id my_building --vector-path Data/my_building/vector_store --ground-truth my_questions.json
```

`ingest_building.py` calls the embedding API and writes to Neo4j.

**Be careful:**
- `python -m bim_rag.ingest.pipeline` (run as a script) rebuilds `Data/Chamchuri` and its vector
  store. That vector store is the one used for the paper, so do not run it on the original data.
- Building a graph first deletes every node with the same `workspace_id` (`DETACH DELETE`).
  Use a new workspace id for new data.
- Git tag `pre-planB-2026-10-01` and workspace `chamchuri_01_v1` are the paper snapshot.
  Leave them as they are.
- Git tag `before-refactor` is the last state before the files were moved. Some report scripts
  (`make_appendix.py`, `make_mixed_pairs_analysis.py`) read the prompts from it, so keep this tag too.

## Layout

```
src/bim_rag/
  config.py          paths and env var names, all in one place
  ingest/            IFC + Excel -> JSON -> Neo4j graph and FAISS vector store
  agents/            Graph, Vector and Hybrid agents (one building)
  multi_building/    the same three agents for several buildings, plus building routing
  routing/           keyword and LLM routers that choose an agent
  evaluation/        grading, evaluation runs, k sweep, regrading
  question_gen/      builds and checks question sets from the data
  baselines/         plain text-to-Cypher baseline
  reporting/         turns results into report tables and figures
scripts/             command line entry points (one per task)
synthetic/           seeded synthetic building for the multi-building tests
tests/               checks (most need the private data)
experiments/         frozen ablation from 13 Nov 2026, kept as it was run
archive/             old code, not used (see archive/README.md)
```

`Results/INDEX.md` lists which script produces each report table and figure.
`Results/PATH_MAP.csv` maps the old file paths to the new ones.

## Environment variables

See `.env.example`. The code reads `Gemini_key`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`
and, if set, `GRAPH_CACHE_TTL_SECONDS`.
