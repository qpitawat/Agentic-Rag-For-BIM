import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bim_rag.agents import graph_agent as ga  # noqa: E402
from bim_rag.agents import vector_agent as va  # noqa: E402
from bim_rag.agents import hybrid_agent as ha  # noqa: E402

# dummy inputs: Graph and Hybrid must build the same Cypher prompt from the same input
_DUMMY_WORKSPACE = "test_workspace"
_DUMMY_QUERY = "What brand is FCU-6-22?"
_DUMMY_SCHEMA = "DUMMY SCHEMA TEXT — content is irrelevant, only byte-identity matters"

# refusal rule as lowercase substrings that all three answer prompts must contain;
# the text around them may differ
REQUIRED_REFUSAL_ANCHORS = [
    "default to answering",
    "never a reason to refuse",
    "i don't know",
    "completely empty",
    "name all of them",
    "do not collapse",
]


def test_cypher_prompt_template_byte_identical_graph_vs_hybrid():
    g_prompt = ga._build_cypher_prompt(_DUMMY_WORKSPACE, _DUMMY_QUERY, _DUMMY_SCHEMA)
    h_prompt = ha._build_cypher_prompt(_DUMMY_WORKSPACE, _DUMMY_QUERY, _DUMMY_SCHEMA)
    assert g_prompt == h_prompt, (
        "hybrid_agent._build_cypher_prompt() differs from graph_agent's. "
        "Hybrid keeps a copy of the Graph Cypher prompt; copy the change over."
    )


def test_few_shot_examples_byte_identical_graph_vs_hybrid():
    assert ga._FEW_SHOT_EXAMPLES == ha._FEW_SHOT_EXAMPLES, (
        "hybrid_agent._FEW_SHOT_EXAMPLES differs from graph_agent's; copy the change over."
    )


def _get_answer_prompts() -> dict[str, str]:
    return {
        "agents/graph_agent.py (_build_answer_prompt)": ga._build_answer_prompt("dummy graph data", _DUMMY_QUERY),
        "agents/vector_agent.py (_build_answer_prompt)": va._build_answer_prompt("dummy context", _DUMMY_QUERY),
        "agents/hybrid_agent.py (_build_synthesis_prompt)": ha._build_synthesis_prompt(
            "dummy graph data", "dummy vector data", _DUMMY_QUERY
        ),
    }


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def test_refusal_policy_anchors_present_in_all_agents():
    prompts = _get_answer_prompts()
    missing: dict[str, list[str]] = {}
    for label, text in prompts.items():
        normalized = _normalize(text)
        gaps = [anchor for anchor in REQUIRED_REFUSAL_ANCHORS if anchor not in normalized]
        if gaps:
            missing[label] = gaps

    assert not missing, (
        "Refusal rules differ between agents. Missing phrases per file:\n"
        + "\n".join(f"  - {label}: {gaps}" for label, gaps in missing.items())
    )


def test_refusal_policy_still_permits_refusal():
    prompts = _get_answer_prompts()
    for label, text in prompts.items():
        assert '"I don\'t know"' in text, (
            f'{label} must still ask for the exact answer "I don\'t know" '
            f"(grading of must_reject cases needs it)."
        )
