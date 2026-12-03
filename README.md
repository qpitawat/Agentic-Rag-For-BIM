# BIM RAG

Ask questions about a building in Thai or English and get answers from its BIM model (IFC) and
equipment list (Excel).

This is the code for a research project that compares three agents:

| Agent | How it finds the data |
|---|---|
| Graph | The LLM writes a Cypher query, which runs on Neo4j |
| Vector | FAISS search over one text chunk per building element |
| Hybrid | Runs both, then writes one answer from the two results |

The research runs used Gemini `gemini-2.5-flash` for the LLM and `gemini-embedding-2` for embeddings.

There is also a web demo in `Demo/`: upload an IFC file, ask a question, and see the answer
highlighted in a 3D view of the building.

## Contents

1. [Install](#1-install)
2. [Settings (.env)](#2-settings-env)
3. [Run the demo](#3-run-the-demo)
4. [Run the research code](#4-run-the-research-code)
5. [Folders](#5-folders)
6. [Things not to break](#6-things-not-to-break)

## 1. Install

You need:

- Python 3.12 (the runs used 3.12.7)
- Neo4j, for the Graph and Hybrid agents and for the demo
- Node.js 20.19+ or 22.12+, only for the demo web page

Run every command from the repo root:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Check that it works. This test needs no API key, no Neo4j and no data:

```bash
python tests/test_refusal_metrics.py
```

## 2. Settings (.env)

Copy the template and fill it in:

```bash
cp .env.example .env
```

| Variable | What to put | Needed for |
|---|---|---|
| `Gemini_key` | your Gemini API key | everything that calls Gemini |
| `NEO4J_URI` | e.g. `bolt://localhost:7687` | Graph, Hybrid, demo |
| `NEO4J_USERNAME`, `NEO4J_PASSWORD` | your Neo4j login | Graph, Hybrid, demo |
| `GRAPH_CACHE_TTL_SECONDS` | `1800`, or delete the line | Graph, Hybrid |
| `DEMO_LLM_MODEL` | a current Gemini Flash model id | demo chat |
| `DEMO_EMBEDDING_MODEL` | leave empty (default `models/gemini-embedding-2`) | demo |
| `DEMO_MAX_EMBED_CHUNKS` | leave empty (default 1500) | demo |
| `DEMO_DATA_DIR` | leave empty (default `demo_data/`) | demo |

Do not leave `GRAPH_CACHE_TTL_SECONDS=` with an empty value. The agents fail on start if you do.
Never commit `.env`.

## 3. Run the demo

The demo runs the same three agents as the research, with the same prompts. Full details are in
[Demo/README.md](Demo/README.md).

**Step 1. Start Neo4j** and check that `.env` has the Neo4j login and `DEMO_LLM_MODEL`.

**Step 2. Start the backend** (terminal 1, from the repo root):

```bash
.venv\Scripts\python -m uvicorn app:app --app-dir Demo/backend --port 8000
```

**Step 3. Start the web page** (terminal 2):

```bash
cd Demo/frontend
npm install        # first time only
npm run dev
```

**Step 4. Open http://localhost:5173**

- Click **Upload IFC** and pick a file. A small sample is `Data/DuplexTest/Duplex_A_20110907.ifc`.
- The demo builds the graph, then shows how many embedding calls it needs and waits for you.
  Click **Skip** to use Graph mode only (no cost), or confirm to build the vector store (paid).
- Pick a mode (Hybrid, Graph, Vector or LLM router), then type a question or click one of the
  sample questions. The elements behind the answer turn blue in the 3D view.

**Before a live presentation:** ask the sample questions once, then click **Save session**. On
stage, tick **Replay**. Saved answers come back without calling the API, so the demo still works
if the network is down.

Backend test (uses local Neo4j, no paid calls):

```bash
.venv\Scripts\python Demo/tests/test_backend.py
```

## 4. Run the research code

`Data/` and `Results/` are not in git. They hold a real building's model and equipment list,
which cannot be shared. To try the agents, use your own IFC and Excel files:

```bash
# build the graph and vector store (calls the embedding API, writes to Neo4j)
python scripts/ingest_building.py model.ifc equipment.xlsx --workspace-id my_building

# ask the questions in a question set and grade the answers
python scripts/evaluate_agents.py --agent all --workspace-id my_building \
    --vector-path Data/my_building/vector_store --ground-truth my_questions.json
```

Every command is a script in `scripts/`. Names start with what they do: `build_`, `evaluate_`,
`run_`, `make_` (report tables and figures). `Results/INDEX.md` lists which script makes each
table and figure in the report.

## 5. Folders

```
src/bim_rag/         the research code
  ingest/            IFC + Excel -> JSON -> Neo4j graph and FAISS vector store
  agents/            Graph, Vector and Hybrid agents for one building
  multi_building/    the same three agents for several buildings
  routing/           routers that choose an agent for each question
  evaluation/        grading and evaluation runs
  question_gen/      builds and checks question sets from the data
  reporting/         report tables and figures
  config.py          paths and environment variable names
scripts/             command line entry points
Demo/                web demo (backend/ FastAPI, frontend/ Vite + 3D viewer)
tests/               checks (most need the private data)
synthetic/           seeded synthetic building for the multi-building tests
experiments/         ablation from 13 Nov 2026, kept as it was run
archive/             old code that is no longer used
```

## 6. Things not to break

- `python -m bim_rag.ingest.pipeline` rebuilds `Data/Chamchuri` and its vector store, which is
  the one used in the paper. Do not run it on the original data.
- Building a graph first deletes every node with the same `workspace_id`. Use a new workspace id
  for new data. The demo only uses `demo_*` workspaces.
- Keep git tag `pre-planB-2026-10-01` and Neo4j workspace `chamchuri_01_v1` as they are. They are
  the paper snapshot. Never push this tag: push with `git push origin main`, not `--tags`.
- Keep git tag `before-refactor`. `make_appendix.py` and `make_mixed_pairs_analysis.py` read the
  prompts from it.
