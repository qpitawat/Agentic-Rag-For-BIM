import sys
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

_model_dir = str(Path(__file__).parent)
if _model_dir not in sys.path:
    sys.path.insert(0, _model_dir)

from VectorAgent import vector_agent_node
from HybridAgent import hybrid_agent_node


class AgentState(TypedDict):
    query:         str
    workspace_id:  str
    vector_path:   str
    top_k:         int
    final_answer:  str
    vector_result: str
    graph_result:  str
    cypher_query:  str
    usage:         dict
    timing:        dict
    total_tokens:  int
    log:           list[str]


VALID_MODES = ("vector", "hybrid")
_MODE_NODES = {"vector": vector_agent_node, "hybrid": hybrid_agent_node}


@lru_cache(maxsize=len(VALID_MODES))
def _compiled_graph(mode: str = "hybrid"):
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r} — expected one of {VALID_MODES}")

    workflow = StateGraph(AgentState)
    workflow.add_node(mode, _MODE_NODES[mode])
    workflow.add_edge(START, mode)
    workflow.add_edge(mode, END)
    return workflow.compile()


def create_master_agent(mode: str = "hybrid"):
    return _compiled_graph(mode)


if __name__ == "__main__":
    agent = create_master_agent("hybrid")
    question = "On which floor is FCU-M2-04?"

    state = {
        "query":        question,
        "workspace_id": "chamchuri_01",
        "vector_path":  "Data/Chamchuri/vector_store",
        "log":          [],
    }

    result = agent.invoke(state)
    print("\nExecution Log:")
    for step in result["log"]:
        print(f"  {step}")
    print(f"\nFinal Answer:\n{result['final_answer']}")
