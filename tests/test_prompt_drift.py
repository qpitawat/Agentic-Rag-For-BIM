"""
GraphAgent, VectorAgent and HybridAgent each build their own prompts — HybridAgent is
deliberately self-contained (see model/HybridAgent.py's module docstring) rather than
importing GraphAgent/VectorAgent, which trades a little duplication for isolation. That
duplication is exactly how Vector/Hybrid's answer prompt went stale relative to
GraphAgent's before: nothing forced a review when GraphAgent's prompt was rewritten.

This test is that missing forcing function. It checks two different kinds of sync:

1. Byte-identical: the cypher-gen prompt blocks HybridAgent copied from GraphAgent
   (the prompt template + few-shot examples) must still produce IDENTICAL text for
   identical inputs. These are meant to be a verbatim copy, not just "similar".

2. Semantic: the three agents' answer/synthesis prompts use different wording by
   design (GraphAgent sees "rows", VectorAgent sees "chunks", HybridAgent sees both),
   so they can't be byte-compared. Instead this asserts each one still contains the
   same set of REFUSAL POLICY anchor phrases — DEFAULT TO ANSWERING, the "never refuse
   over messy/duplicate/partial data" rule, the narrowed "I don't know" condition, and
   the "name all identifiers" rule. A prompt rewrite that drops one of these from only
   one agent is exactly the kind of silent divergence that made the three-way agent
   comparison invalid before.
"""
import re
import sys
from pathlib import Path

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

import model.GraphAgent as ga
import model.VectorAgent as va
import model.HybridAgent as ha

# Dummy inputs for the cypher-prompt byte-identity check — content doesn't matter, only
# that GraphAgent's and HybridAgent's copies produce IDENTICAL output for IDENTICAL input.
_DUMMY_WORKSPACE = "test_workspace"
_DUMMY_QUERY = "What brand is FCU-6-22?"
_DUMMY_SCHEMA = "DUMMY SCHEMA TEXT — content is irrelevant, only byte-identity matters"

# The refusal policy, as a set of required lowercase substrings. Each must appear in
# ALL THREE agents' answer-generation prompt text. Wording around them may legitimately
# differ (rows vs chunks vs rows/chunks) — these anchors are the parts that must not.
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
        "model/HybridAgent.py's _build_cypher_prompt() has drifted from "
        "model/GraphAgent.py's — HybridAgent is supposed to hold a byte-for-byte copy "
        "of GraphAgent's cypher-gen prompt (see HybridAgent.py's module docstring and "
        "PART 3 of the task that introduced this). Re-copy the current GraphAgent "
        "text into HybridAgent, or if the change was intentional on the GraphAgent "
        "side, port it to HybridAgent's copy too."
    )


def test_few_shot_examples_byte_identical_graph_vs_hybrid():
    assert ga._FEW_SHOT_EXAMPLES == ha._FEW_SHOT_EXAMPLES, (
        "model/HybridAgent.py's _FEW_SHOT_EXAMPLES has drifted from "
        "model/GraphAgent.py's copy — re-sync them (see HybridAgent.py's module "
        "docstring)."
    )


def _get_answer_prompts() -> dict[str, str]:
    return {
        "model/GraphAgent.py (_build_answer_prompt)": ga._build_answer_prompt("dummy graph data", _DUMMY_QUERY),
        "model/VectorAgent.py (_build_answer_prompt)": va._build_answer_prompt("dummy context", _DUMMY_QUERY),
        "model/HybridAgent.py (_build_synthesis_prompt)": ha._build_synthesis_prompt(
            "dummy graph data", "dummy vector data", _DUMMY_QUERY
        ),
    }


def _normalize(text: str) -> str:
    """Collapse whitespace runs (including line-wrap newlines + indentation inside the
    prompt's f-string) to single spaces so substring checks aren't tripped up by
    incidental line-wrapping differences between files."""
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
        "Refusal policy has drifted out of sync between agents. Missing anchor "
        "phrase(s) per file:\n"
        + "\n".join(f"  - {label}: {gaps}" for label, gaps in missing.items())
        + "\n\nAll three agents' answer prompts must express the same refusal policy "
          "(DEFAULT TO ANSWERING; multiple/duplicate/partial rows or chunks are never "
          "by themselves a reason to refuse; narrowed 'I don't know' condition; name "
          "all identifiers) — wording may adapt to each agent's context shape (rows / "
          "chunks / both), but not drop these anchors. See PART 2 of the task that "
          "introduced this test."
    )


def test_refusal_policy_still_permits_refusal():
    """The sync must not accidentally weaken the ability to refuse — the
    negative/must_reject ground-truth cases depend on the model still saying
    "I don't know" when the context is genuinely empty or doesn't contain the asked-for
    field. Checks the exact required phrase is still present verbatim (not paraphrased
    away) in all three prompts."""
    prompts = _get_answer_prompts()
    for label, text in prompts.items():
        assert '"I don\'t know"' in text, (
            f"{label} no longer instructs the model to respond with the exact phrase "
            f'"I don\'t know" — this would break grading for must_reject ground-truth '
            f"cases."
        )
