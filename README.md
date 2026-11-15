# AgenticAI BIM Query System

Multi-agent RAG system for querying Building Information Modeling (BIM) data in natural language.
Combines IFC parsing, a Brick Schema ontology layer, Neo4j graph traversal, and FAISS semantic search
into a LangGraph-orchestrated pipeline with an iterative Judge-driven retry loop.

---

## System Architecture

```
╔══════════════════════════════════════════════════════════════════╗
║                        DATA PIPELINE                            ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  ┌──────────────┐   ┌───────────────────┐                       ║
║  │  IFC File    │   │  Excel (BMS data) │                       ║
║  │  (.ifc)      │   │  equipment specs  │                       ║
║  └──────┬───────┘   └────────┬──────────┘                       ║
║         │                    │                                   ║
║         └─────────┬──────────┘                                   ║
║                   ▼                                              ║
║  ┌────────────────────────────────────────┐                      ║
║  │          ifc_to_json.py               │                      ║
║  │        + bim_ontology.py              │                      ║
║  │                                        │                      ║
║  │  • Parse IFC elements (IfcProduct)     │                      ║
║  │  • Fuse Excel rows by tag/name match   │                      ║
║  │  • Thai column names → English         │                      ║
║  │    (ชนิด→type, ยี่ห้อ→brand, …)       │                      ║
║  │  • Alias normalization                 │                      ║
║  │    (BTU / btu / Cooling Capacity       │                      ║
║  │     → cooling_capacity_btu)            │                      ║
║  │  • IFC type → Brick Schema class       │                      ║
║  │    (IfcBuildingElementProxy+CCTV       │                      ║
║  │     → brick_class: "Camera")           │                      ║
║  │  • Relation normalization              │                      ║
║  │    (IFCRELCONTAINEDINSPATIALSTRUCTURE  │                      ║
║  │     → LOCATED_IN)                     │                      ║
║  └──────────────────┬─────────────────────┘                      ║
║                     ▼                                            ║
║             unified_data.json                                    ║
║                     │                                            ║
║          ┌──────────┴──────────┐                                 ║
║          ▼                     ▼                                 ║
║  ┌───────────────┐   ┌──────────────────────────────┐           ║
║  │json_to_vector │   │  json_to_graph_*.py           │           ║
║  │    .py        │   │                                │           ║
║  │               │   │  CONSOLIDATED          DECOMPOSED         ║
║  │ BAAI/bge-m3   │   │  ─────────────         ─────────          ║
║  │ embeddings    │   │  (:Asset {             (:Asset)           ║
║  │               │   │    name, tag,          -[:NAME]→(:Name)  ║
║  │ Brick class   │   │    floor, brand,       -[:TAG]→(:Tag)    ║
║  │ + canonical   │   │    brick_class,        -[:HAS_PROPERTY]  ║
║  │ property      │   │    ifc_type, …})          →(:Property)   ║
║  │ names in      │   │  -[:LOCATED_IN]→       -[:LOCATED_IN]→  ║
║  │ document text │   │  -[:CONNECTED_TO]→     -[:CONNECTED_TO]→ ║
║  └───────┬───────┘   └─────────────────────────────────┘        ║
║          ▼                     ▼                                 ║
║   FAISS vector store      Neo4j Graph DB                         ║
║   (shared, both schemas)  (one instance per schema type)         ║
╚══════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════╗
║                      AGENT SYSTEM                               ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║   User Query                                                     ║
║       │                                                          ║
║       ▼                                                          ║
║  ┌─────────────────────────────────────────────────────────┐     ║
║  │  SUPERVISOR  (MainAgent)                                │     ║
║  │                                                         │     ║
║  │  • Picks route: vector / graph / both                   │     ║
║  │  • Avoids routes already tried (routes_tried list)      │     ║
║  │  • Extracts search_keyword for FAISS                    │     ║
║  │  On retry: reads graph_result + vector_result directly  │     ║
║  │    to diagnose what failed — does NOT read judge_verdict│     ║
║  └──────────────────────────┬──────────────────────────────┘     ║
║                             │ route                              ║
║              ┌──────────────┼──────────────┐                     ║
║              │ vector       │ both         │ graph               ║
║              ▼              ▼              ▼                     ║
║       ┌────────────┐  ┌────────────┐ ┌────────────┐             ║
║       │   VECTOR   │  │   VECTOR   │ │   GRAPH    │             ║
║       │   AGENT    │  │   AGENT    │ │   AGENT    │             ║
║       │            │  │     +      │ │            │             ║
║       │ FAISS      │  │   GRAPH    │ │ LLM gen.   │             ║
║       │ semantic   │  │   AGENT    │ │ Cypher →   │             ║
║       │ search     │  │ (sequential│ │ Neo4j exec │             ║
║       │ top-10 doc │  │  vector    │ │            │             ║
║       │            │  │  → graph   │ │ schema:    │             ║
║       │            │  │  hint inj.)│ │ consolidated│            ║
║       └─────┬──────┘  └─────┬──────┘ │ OR decomposed           ║
║             │               │        └─────┬──────┘             ║
║             └───────────────┴──────────────┘                     ║
║                             │                                    ║
║                             ▼                                    ║
║                   ┌─────────────────────┐                        ║
║                   │    SYNTHESIZER      │                        ║
║                   │                     │                        ║
║                   │  Merges vector +    │                        ║
║                   │  graph contexts     │                        ║
║                   │  into one answer.   │                        ║
║                   │  Only states facts  │                        ║
║                   │  from context.      │                        ║
║                   └──────────┬──────────┘                        ║
║                              │ final_answer                      ║
║                              ▼                                   ║
║                   ┌─────────────────────────────────────────┐    ║
║                   │            JUDGE AGENT                  │    ║
║                   │                                         │    ║
║                   │  Receives:                              │    ║
║                   │    query, final_answer,                 │    ║
║                   │    route used, cypher generated,        │    ║
║                   │    raw graph result, raw vector result  │    ║
║                   │                                         │    ║
║                   │  Verdict:                               │    ║
║                   │  ┌─────────────┬───────────────────┐   │    ║
║                   │  │ PASS        │ complete & correct │   │    ║
║                   │  │ PARTIAL     │ correct, missing   │   │    ║
║                   │  │             │ some query aspects │   │    ║
║                   │  │ RETRIEVAL   │ DB returned empty, │   │    ║
║                   │  │ _MISS       │ 0 rows, or error   │   │    ║
║                   │  │ HALLUCIN-   │ answer claims fact │   │    ║
║                   │  │ ATION       │ not in context     │   │    ║
║                   │  └─────────────┴───────────────────┘   │    ║
║                   │  verdict → recorded in log for evaluation    ║
║                   │  does NOT control retry flow                 ║
║                   └──────────────────┬──────────────────────┘    ║
║                                      │                           ║
║                              MainAgent confidence check          ║
║                              (rule-based, no LLM call)           ║
║                                      │                           ║
║               ┌──────────────────────┤                           ║
║               │ confident            │ not confident             ║
║               │ (retrieval has data  │ (retrieval empty OR       ║
║               │  AND answer is       │  answer says "don't have  ║
║               │  specific)           │  enough information")     ║
║               ▼                      ▼                           ║
║           ┌───────┐          SUPERVISOR (retry)                  ║
║           │  END  │          reads graph_result + vector_result  ║
║           └───────┘          to pick a better route              ║
║                              Max 3 iterations total              ║
╚══════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════╗
║                       EVALUATION                                ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  test_graph.py            test_agent.py                          ║
║  ─────────────────        ──────────────────────                 ║
║  Direct schema test       Full pipeline test                     ║
║                                                                  ║
║  LLM                      Supervisor → [Vector] →               ║
║   → Cypher                [Graph → Cypher] → Synthesizer         ║
║   → Execute               → Judge                                ║
║   → record                → record                              ║
║                                                                  ║
║  Measures:                Measures:                              ║
║  • Cypher quality         • Route chosen                         ║
║  • LLM/exec time          • Iterations to PASS                   ║
║  • Token counts           • Judge verdict per run                ║
║  • Result sample          • Final answer quality                 ║
║                           • Total wall-clock time                ║
║                                                                  ║
║  10 queries × 5 runs      10 queries × 3 runs                    ║
║  → eval_{schema}_{ts}     → eval_agent_{schema}_{ts}.xlsx        ║
║     .xlsx                                                        ║
║                                                                  ║
║  Both use workspace_id="chamchuri_01"                            ║
║  Switch Neo4j instance between consolidated and decomposed runs  ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## BIM Ontology Layer (`bim_ontology.py`)

Normalizes raw IFC and Excel data into consistent, human-readable names.

| Feature | Input | Output |
|---|---|---|
| Thai → English | `ชนิด`, `ยี่ห้อ`, `ลำดับ` | `type`, `brand`, `sequence` |
| Alias resolution | `BTU`, `btu`, `Cooling Capacity` | `cooling_capacity_btu` |
| Excel prefix strip | `Excel.Floor` | `floor` |
| IFC → Brick class | `IfcBuildingElementProxy` + CCTV sheet | `Camera` |
| System refinement | `IfcFlowTerminal` + AC_Split sheet | `Fan_Coil_Unit` |
| Relation names | `IFCRELCONTAINEDINSPATIALSTRUCTURE` | `LOCATED_IN` |

---

## Graph Schema Comparison

| Aspect | Consolidated | Decomposed |
|---|---|---|
| Node labels | `:Asset` only | `:Asset`, `:Name`, `:Tag`, `:Property` |
| Relationships | `LOCATED_IN`, `CONNECTED_TO` | + `NAME`, `TAG`, `HAS_PROPERTY` |
| Property access | `a.floor`, `a.brand` (direct) | traverse `→(:Property {key:"floor"})` |
| LLM Cypher complexity | Low | Higher (more hops) |
| Shared-value queries | Scan all assets | Traverse shared Property node |
| Neo4j instance | separate instance | separate instance |
| Workspace ID | `chamchuri_01` | `chamchuri_01` |

---

## Agent State Flow

```
AgentState fields:
  query, route, search_keyword    ← set by Supervisor
  vector_result                   ← set by VectorAgent
  graph_result, cypher_query      ← set by GraphAgent
  final_answer                    ← set by Synthesizer
  judge_verdict, judge_reasoning  ← set by JudgeAgent (evaluation/log only — NOT used for routing)
  retry_hint                      ← set by JudgeAgent (advisory, not read by Supervisor)
  routes_tried                    ← accumulated by Supervisor each iteration
  iterations                      ← incremented by JudgeAgent
  workspace_id, vector_path       ← configured at startup
  graph_schema                    ← "consolidated" | "decomposed"

Retry decision (MainAgent _route_from_judge — rule-based, no LLM):
  retry if: graph_result is empty OR vector_result is empty
         OR final_answer contains "don't have enough information"
  END  if: retrieval returned data AND answer is specific
        OR max iterations (3) reached
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure .env
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
Gemini_key=...

# 3. Run data pipeline (once per graph schema, against correct Neo4j instance)
python data_pipeline.py

# 4. Test schema Cypher quality (switch Neo4j instance first)
python test_graph.py --type consolidated
python test_graph.py --type decomposed

# 5. Test full agent pipeline (switch Neo4j instance first)
python test_agent.py --type consolidated
python test_agent.py --type decomposed

# 6. Run agent directly
cd model && python MainAgent.py
```

---

## File Structure

```
src/
├── bim_ontology.py               Ontology: Thai→EN, alias, IFC→Brick, relation names
├── ifc_to_json.py                Step 1: IFC + Excel → unified_data.json
├── json_to_vector.py             Step 2: JSON → FAISS vector store
├── json_to_graph_consolidated.py Step 3a: JSON → Neo4j flat schema
├── json_to_graph_decomposed.py   Step 3b: JSON → Neo4j node-per-value schema
├── data_pipeline.py              Runs all 3 steps end-to-end
├── test_graph.py                 Schema Cypher quality evaluation (direct LLM→Cypher)
├── test_agent.py                 Full pipeline evaluation (end-to-end with Judge)
├── model/
│   ├── MainAgent.py              LangGraph orchestrator + Supervisor + Synthesizer
│   ├── GraphAgent.py             Neo4j Cypher generation + execution (both schemas)
│   ├── VectorAgent.py            FAISS semantic search
│   └── JudgeAgent.py             Answer quality: PASS/PARTIAL/RETRIEVAL_MISS/HALLUCINATION
├── Results/                      xlsx outputs from test_graph.py and test_agent.py
└── Data/
    └── Chamchuri/
        ├── debug_json/unified_data.json
        └── vector_store/
```

---

## Key Design Decisions

**Why Brick Schema?**
IFC types like `IfcBuildingElementProxy` are too generic for LLM Cypher generation.
Mapping to Brick Schema classes (`Camera`, `Fan_Coil_Unit`, `Elevator`) lets the LLM write
`WHERE a.brick_class = 'Camera'` instead of reasoning about raw IFC types + Excel sheet names.

**Why two graph schemas?**
Consolidated is simpler for LLM-generated Cypher (direct property access, no traversal).
Decomposed enables shared-value graph queries but requires more hops.
`test_graph.py` and `test_agent.py` benchmark both to determine which performs better in production.

**Why 4 judge verdicts instead of PASS/RETRY?**
The 4 verdicts (PASS / PARTIAL / RETRIEVAL_MISS / HALLUCINATION) are for **evaluation and
analysis only** — they are recorded in the xlsx and MLflow but do NOT control retry routing.
This separation keeps the Judge as a pure observer: its verdict cannot be influenced by
knowing it has routing power, producing more honest evaluation data.

The retry decision is made by MainAgent independently via rule-based confidence checks
(is retrieval empty? does the answer express uncertainty?) rather than reading the verdict.
The Supervisor then reads the raw retrieval results to diagnose what failed and pick a better route.

**Why vector hints injected into GraphAgent?**
FAISS retrieval returns exact element names and IDs from the vector store.
These are injected into the GraphAgent prompt so the LLM can anchor Cypher
`WHERE` clauses on real entity names rather than guessing string formats.
