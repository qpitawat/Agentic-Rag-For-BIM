# Demo app

A web prototype for the project defense. You upload an IFC file, ask questions about the building,
and see the answer next to the elements it came from, highlighted in a 3D viewer.

The backend is a thin FastAPI layer over the research code in `src/bim_rag`. It runs the same Graph,
Vector and Hybrid agents and the same LLM router as the report, with the same prompts, Cypher
few-shots, top-k and repair loop (max 3). Only two things are set in the demo process at startup:
the chat model (from `DEMO_LLM_MODEL`, temperature 0) and a wrapper on the retriever, which records
the chunks it returned.

```
Demo/
  backend/    FastAPI app (app.py), ingest, evidence, demo questions, workspace guards
  frontend/   Vite + TypeScript + That Open components 3.6 (fragments v2)
  tests/      backend checks (local Neo4j, no paid calls)
```

## Run

You need Python 3.12 with the repo's `.venv`, Neo4j running, and Node 20.19+ or 22.12+ (for Vite 8).

Set these in the repo's `.env` (see `.env.example`):

| Variable | Needed for |
|---|---|
| `Gemini_key` | chat and embedding |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | graph |
| `DEMO_LLM_MODEL` | chat model for every agent, e.g. a current Gemini Flash model id |
| `DEMO_EMBEDDING_MODEL` | optional, default `models/gemini-embedding-2` (same as the research stores) |
| `DEMO_MAX_EMBED_CHUNKS` | optional, default 1500; bigger models are refused |
| `DEMO_DATA_DIR` | optional, default `demo_data/` (gitignored) |

Backend (from the repo root):

```bash
.venv\Scripts\python -m uvicorn app:app --app-dir Demo/backend --port 8000
```

Frontend:

```bash
cd Demo/frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` to port 8000.

Tests (local Neo4j, no LLM or embedding calls):

```bash
.venv\Scripts\python Demo/tests/test_backend.py
```

## What happens on upload

1. **Parsing IFC.** The file is saved and `ifc_to_json` extracts the elements from IFC property sets
   only. The research pipeline also merges an Excel asset sheet; uploads skip it.
2. **Building graph.** `graph_consolidated` loads the elements into Neo4j under the workspace
   `demo_<first 12 hex of the file's sha256>`.
3. **Confirm.** The dialog shows the element count and the number of embedding calls before anything
   is paid for. "Skip" keeps the model graph-only; Graph mode works without embedding.
4. **Embedding chunks.** One chunk per element, the same text as the research vector stores.
5. **Ready.**

Uploading the same file again reuses the workspace if its graph is still in Neo4j. If its vector store
exists, it is not embedded again.

## Evidence

- **Graph path:** the agent's final Cypher runs once more as a read-only query. The only change is that
  it also returns `global_id` of a node variable. A plain `RETURN` gets `, v.global_id AS __gid` added,
  so `ORDER BY` and `LIMIT` still apply. A `RETURN` with `count`, `sum` and similar returns the ids of
  the rows that were aggregated. Variables that are out of scope at the `RETURN` are skipped. `UNION`
  queries give no evidence.
- **Vector path:** the research answer prompt is not changed. After the answer, one extra call with
  structured output asks which retrieved chunks the answer used. Ids that were not retrieved are
  dropped.
- **Hybrid:** both of the above.
- Evidence is only ids that exist in the uploaded model. A declined answer has no evidence.

**Declined answers.** An answer is declined when the agent says "I don't know", or when there is no
evidence and the question names a storey or an asset id that is not in the model. The reason shown is
taken from the data (missing storey, unknown id, empty graph result, failed Cypher repair).

## Replay mode (for the live demo)

1. Before the defense, ask the demo questions live.
2. Click **Save session**. The answers, evidence, Cypher and route are stored in the browser and in
   `demo_data/replays/`, and downloaded as `replay_<model>.json`.
3. On stage, tick **Replay**. Questions from the saved session are answered from the saved JSON with no
   API call, and the viewer still highlights the evidence. **Load** imports a saved file into another
   browser.

The browser also caches the converted model, the element list and the demo questions. With Replay on,
the demo works even if the backend or the network is down, as long as the model was opened once in
that browser.

## Safety

- Every write goes to a `demo_*` workspace (`workspace.require_demo_ws`) and under `demo_data/`
  (`workspace.demo_dir`). `chamchuri_01_v1` and the other research workspaces are refused, and so is
  any path under `Data/`. The paper vector store `Data/Chamchuri/vector_store` is never opened.
- `DELETE /api/models/{id}` only accepts `demo_*` ids.
- Embedding starts only after the user confirms in the dialog.

## API

| Method | Path | |
|---|---|---|
| POST | `/api/models` | upload IFC (multipart); parses and returns the summary and chunk estimate, graph build continues in the background |
| GET | `/api/models`, `/api/models/{id}` | list, one model |
| GET | `/api/models/{id}/progress` | server-sent events for the ingest steps |
| POST | `/api/models/{id}/embed` | start embedding (after the user confirms) |
| GET | `/api/models/{id}/ifc`, `/elements`, `/questions` | IFC file, element index, demo questions |
| POST | `/api/models/{id}/chat` | `{question, mode}` with mode `hybrid`, `graph`, `vector` or `router` |
| DELETE | `/api/models/{id}` | remove graph, vector store and files (`demo_*` only) |
| PUT/GET | `/api/replays/{name}` | saved sessions |

Chat returns `answer, declined, decline_reason, evidence[{global_id, name, ifc_type, storey, why}],
route, cypher, retrieved_chunk_ids, latency_ms, tokens`.

## 2-minute demo script (Duplex_A sample from buildingSMART)

The demo questions are built from the uploaded model's data and prefer things that are easy to see
(doors, windows, furniture). For `Duplex_A_20110907.ifc` they are:

| # | Kind | Question | The data says |
|---|---|---|---|
| 1 | factual | Which storey is "M_Single-Flush:0762 x 2032mm:0762 x 2032mm:150257" on? | Level 1 |
| 2 | relational | How many doors are on Level 1? | 6 |
| 3 | furniture | How many beds are in the building? | 4 |
| 4 | multi-hop | How many windows are on the same storey as "M_Single-Flush:1250mm x 2010mm:1250mm x 2010mm:146596"? | 4 (Level 1) |
| 5 | storeys | How many storeys does this building have? | 4 (T/FDN, Level 1, Level 2, Roof) |
| 6 | storey not in building | How many doors are on Level 3? | no answer |
| 7 | fake asset id | Which storey is asset FCU-60-766 located on? | no answer |

Furniture in this model has no storey in the IFC, so the furniture question is about the whole building.

1. **0:00** The Duplex model is in the library. Select it, then orbit and zoom once.
2. **0:15** Ask question 2 in Hybrid mode. The six doors light up in blue and the camera fits to them.
   Open "How I got this" to show the Cypher, the retrieved chunks, the route and the latency.
3. **0:40** Click one chip. The camera goes to that door. Click the door in the model to show its
   properties.
4. **0:55** Ask question 3. The four beds light up.
5. **1:10** Switch to Graph mode and ask question 4, the multi-hop one: from a door to its storey, then
   to the windows on that storey.
6. **1:30** Ask question 6. The red "No answer in the data" badge appears with the reason, and nothing is
   highlighted.
7. **1:45** Ask question 7, a made-up asset id. It is declined the same way.
8. **1:55** Switch to LLM router and ask question 1 to show the route the router picks.

The answers can differ between runs even at temperature 0 (the LLM may write a different Cypher), so
run the questions once beforehand, check the answers, and click **Save session**. On stage, use Replay.

Chat history is kept only while the page is open. A fresh visit starts with an empty chat; saved
Replay sessions are kept.
