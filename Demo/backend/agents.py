import threading
import time

import settings

_lock = threading.Lock()
_mods = None
_captured = threading.local()


class _CapturingRetriever:
    """Same retriever, but keeps the documents it returned so the demo can show and cite them."""

    def __init__(self, inner):
        self.inner = inner

    def invoke(self, query, *a, **kw):
        docs = self.inner.invoke(query, *a, **kw)
        _captured.docs = list(docs)
        return docs


def _wrap(module):
    original = module._get_retriever

    def get_retriever(vector_path, k=module.DEFAULT_TOP_K):
        return _CapturingRetriever(original(vector_path, k))

    module._get_retriever = get_retriever


def load():
    """Import the research agents once and point them at the configured chat model (temperature 0)."""
    global _mods
    with _lock:
        if _mods:
            return _mods
        if not settings.LLM_MODEL:
            raise RuntimeError("DEMO_LLM_MODEL is not set in .env")
        from langchain_google_genai import ChatGoogleGenerativeAI

        from bim_rag.agents import graph_agent, hybrid_agent, vector_agent
        from bim_rag.routing import llm_router

        def chat():
            import os
            return ChatGoogleGenerativeAI(model=settings.LLM_MODEL, temperature=0.0,
                                          google_api_key=os.getenv("Gemini_key"))

        graph_agent.MODEL_NAME = settings.LLM_MODEL
        graph_agent.llm = chat()
        hybrid_agent.MODEL_NAME = settings.LLM_MODEL
        hybrid_agent.llm = chat()
        vector_agent.ANSWER_MODEL_NAME = settings.LLM_MODEL
        vector_agent._llm = chat()
        llm_router.MODEL_NAME = settings.LLM_MODEL
        llm_router._llm = chat()
        _wrap(vector_agent)
        _wrap(hybrid_agent)
        _mods = {"graph": graph_agent, "hybrid": hybrid_agent, "vector": vector_agent, "router": llm_router}
        return _mods


def forget_workspace(ws: str, vector_path: str) -> None:
    """Drop cached schema and vector store of a deleted workspace."""
    if not _mods:
        return
    for m in (_mods["graph"], _mods["hybrid"]):
        m._workspace_states.pop(ws, None)
    for m in (_mods["vector"], _mods["hybrid"]):
        m._vectorstore_cache.pop(vector_path, None)


def run(mode: str, ws: str, vector_path: str | None, question: str) -> dict:
    """Run one research agent. Returns its result plus route, retrieved docs and router tokens."""
    m = load()
    _captured.docs = []
    route, router_tokens = mode, 0
    if mode == "router":
        label, usage = m["router"].classify(question)
        router_tokens = usage.get("total_tokens", 0)
        route = label  # the research router picks "vector" or "hybrid"
    state = {"workspace_id": ws, "query": question, "log": []}
    if vector_path:
        state["vector_path"] = vector_path
    t0 = time.monotonic()
    if route == "graph":
        out = m["graph"].graph_agent_node(state)
    elif route == "vector":
        if not vector_path:
            raise ValueError("this model has no vector store yet (embedding was not run)")
        out = m["vector"].vector_agent_node(state)
    else:
        out = m["hybrid"].hybrid_agent_node(state)
    out["agent_seconds"] = time.monotonic() - t0
    out["route"] = route
    out["router_tokens"] = router_tokens
    out["retrieved_docs"] = getattr(_captured, "docs", [])
    return out
