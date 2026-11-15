"""Build the BEFORE / AFTER agent copies for the poster re-evaluation (2026-11-13).

Source = model/GraphAgent.py and model/HybridAgent.py at git HEAD (ba239d6), i.e. the working
copy WITHOUT its uncommitted extras (answer-prompt rules 6-7, floor-form / lighting / existence /
lift-id / linked-unit rules, TRANE-floor-12 example). The working files are never modified.

  BEFORE = HEAD with fix #1 and fix #3 prompt text replaced by the August (d7afd87) wording,
           and hvac_unit_role hidden from the schema block; fix #2 absent (as in HEAD).
  AFTER  = HEAD + fix #2 (per-element-type field block) + fix #1 extension (no
           Fused_ExcelData_sequence stand-in, check the per-type block).

Every replacement must match exactly once, or the script stops.

  python experiments/cypher_fix_ablation_20261113/make_variants.py
"""
import hashlib
import subprocess
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "variants"
BASE_COMMIT = "HEAD"


def sub1(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[{label}] expected 1 match, found {n}")
    return text.replace(old, new)


# ---------------------------------------------------------------- BEFORE (fixes off)
BEFORE_EDITS = [
    # fix 3: do not ground on hvac_unit_role values (August grounding list)
    ("fix3-grounding-keys",
     '("floor", "type", "system_category", "refrigerant_type", "brand", "unit_role")',
     '("floor", "type", "system_category", "refrigerant_type", "brand")'),
    # fix 3: hide the property key from the flat key list and from langchain's schema text
    ("fix3-hide-prop-key",
     '    grounding_keys = sorted(\n',
     '    prop_keys = [k for k in prop_keys if k != "Fused_ExcelData_hvac_unit_role"]  # BEFORE: fix 3 hidden\n'
     '    grounding_keys = sorted(\n'),
    ("fix3-hide-schema",
     '        db_schema = GRAPH_DB.schema + _get_live_values(workspace_id)\n',
     '        import re as _re  # BEFORE: fix 3 hidden from langchain schema text\n'
     '        _schema = _re.sub(r",\\s*Fused_ExcelData_hvac_unit_role: \\w+", "", GRAPH_DB.schema)\n'
     '        assert "hvac_unit_role" not in _schema, "BEFORE: hvac_unit_role still in schema"\n'
     '        db_schema = _schema + _get_live_values(workspace_id)\n'),
    # fix 3: VRV example back to the August tag-prefix version
    ("fix3-vrv-example",
     """    Filter on `hvac_unit_role`, the field that actually distinguishes them, rather than
    guessing from the tag string)
Cypher: MATCH (a:Asset) WHERE a.workspace_id = $workspace_id
  AND a.Fused_ExcelData_floor = 'M2' AND a.Fused_ExcelData_system_category = 'AC_VRV'
  AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
""",
     """    "Indoor unit" specifically means the FCU-tagged ones; ACU-tagged ones are the outdoor
    condensers and must be excluded even though the category matches both)
Cypher: MATCH (a:Asset) WHERE a.workspace_id = $workspace_id
  AND a.Fused_ExcelData_floor = 'M2' AND a.Fused_ExcelData_system_category = 'AC_VRV'
  AND toLower(a.tag) STARTS WITH 'fcu'
"""),
    # fix 3: the camera-floor-count example exists only to teach hvac_unit_role (absent in August)
    ("fix3-camera-count-example",
     """Q: "How many AC units are on the same floor as camera CEN88-CAM-L-08?" (generic "units" means
    the units a person in the room would call "the AC unit" — the indoor fan-coils — NOT their
    paired outdoor condensers. An indoor unit and its outdoor condenser share the SAME floor
    value, so counting "units on floor X" without filtering hvac_unit_role silently counts one
    physical AC system as two rows and roughly doubles the true count)
Cypher: MATCH (cam:Asset) WHERE cam.workspace_id = $workspace_id AND cam.Fused_ExcelData_camera_id = 'CEN88-CAM-L-08'
  WITH cam.Fused_ExcelData_floor AS sharedFloor
  MATCH (a:Asset) WHERE a.workspace_id = $workspace_id
    AND a.Fused_ExcelData_floor = sharedFloor AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  RETURN sharedFloor AS SharedFloor, collect(DISTINCT a.tag) AS IndoorACUnits,
    count(DISTINCT a.tag) AS UnitCount

""",
     ""),
    # fix 3: AGGREGATION bullet back to August wording
    ("fix3-aggregation-rule",
     """  'AC_VRV'`). Every AC_VRV/AC_Split unit carries `Fused_ExcelData_hvac_unit_role` = 'indoor' or
  'outdoor' — use THIS field to tell them apart (see the VRV EXAMPLE), never a tag-prefix guess.
  An indoor unit and its paired outdoor condenser are stored as separate nodes that share the
  SAME `floor` value, so any "how many units/AC units are on floor X" question MUST filter
  `hvac_unit_role = 'indoor'` by default (that's what "the AC unit" means to a person in the
  room) — omitting this filter silently counts one physical system as two rows and roughly
  doubles the true count (see the camera-floor-count EXAMPLE). Only match 'outdoor' when the
  question explicitly asks about condensers/outdoor units.
""",
     """  'AC_VRV'`). "Indoor unit" / "outdoor unit" then depends on the tag prefix (see the VRV
  EXAMPLE) — check LIVE VALUES for what actually distinguishes them before assuming the
  category alone is specific enough.
"""),
    # fix 1: "only when the kind exists in the schema" clause on the yes/no rule (absent in August)
    ("fix1-existence-clause",
     """  so the answer step can't confirm the comparison and refuses.
  This rule applies ONLY when the asked-about kind of entity/feature actually exists in GRAPH
  SCHEMA / LIVE VALUES. If it appears nowhere there (e.g. a "Wi-Fi module", "helipad",
  "escalator"), do NOT text-search name/tag for it and do NOT substitute a similar-looking type
  (a lift is not an escalator) — follow the `null AS <ThatField>` rule below instead. An empty
  list from such a search reads as a confident "No", but the data simply doesn't record it,
  and the correct answer is "I don't know".
""",
     """  so the answer step can't confirm the comparison and refuses.
"""),
    # fix 1: "missing field -> null, never a similar field" rule (absent in August)
    ("fix1-null-field-rule",
     """- If the question asks for a specific field (e.g. "asset inventory number", "serial number")
  that does not exist ANYWHERE in GRAPH SCHEMA / LIVE VALUES for that entity's kind, RETURN
  `null AS <ThatField>` — do NOT substitute a different, unrelated field (e.g. `a.tag`) as a
  guessed stand-in just because it looks similar (a 3-digit tag is not an inventory number). A
  borrowed value that merely resembles the right shape is a wrong answer; only an actual
  null/empty result lets the answer step correctly say "I don't know" instead of guessing.
""",
     ""),
]

# ---------------------------------------------------------------- AFTER (all 3 fixes on)
FIELD_BLOCK_CODE = '''
    # fix 2: list the fields each element type actually has (keys(a) only returns non-null
    # properties), so the model can see that a requested field does not exist for that type.
    try:
        ft_rows = GRAPH_DB.query(
            "MATCH (a:Asset) WHERE a.workspace_id = $w "
            "WITH coalesce(a.Fused_ExcelData_system_category, a.ifc_type) AS t, keys(a) AS ks "
            "UNWIND ks AS k WITH t, k WHERE t IS NOT NULL AND NOT k IN ['workspace_id', 'global_id'] "
            "RETURN t, collect(DISTINCT k) AS ks ORDER BY t",
            params={"w": workspace_id},
        )
    except Exception as e:
        print(f"Warning: Could not fetch per-type fields: {e}")
        ft_rows = []
    if ft_rows:
        lines.append(
            "\\n=== FIELDS AVAILABLE PER ELEMENT TYPE (element type = Fused_ExcelData_system_category for "
            "Excel-sourced equipment, otherwise ifc_type). These are the ONLY fields each type has: a field "
            "not listed for a type does not exist for it ==="
        )
        for r in ft_rows:
            lines.append(f"{r['t']}: " + ", ".join(sorted(r["ks"])))
'''

AFTER_EDITS = [
    ("fix2-field-block",
     "    lines.extend(floor_lines)\n",
     "    lines.extend(floor_lines)\n" + FIELD_BLOCK_CODE),
    ("fix1-ext-null-field-rule",
     """  that does not exist ANYWHERE in GRAPH SCHEMA / LIVE VALUES for that entity's kind, RETURN
  `null AS <ThatField>` — do NOT substitute a different, unrelated field (e.g. `a.tag`) as a
  guessed stand-in just because it looks similar (a 3-digit tag is not an inventory number). A
""",
     """  that does not exist ANYWHERE in GRAPH SCHEMA / LIVE VALUES for that entity's kind (check the
  entity's type in FIELDS AVAILABLE PER ELEMENT TYPE), RETURN
  `null AS <ThatField>` — do NOT substitute a different, unrelated field (e.g. `a.tag`) as a
  guessed stand-in (and never `Fused_ExcelData_sequence`, which is only the spreadsheet row
  number) just because it looks similar (a 3-digit tag is not an inventory number). A
"""),
]


def main():
    manifest = []
    for agent in ("GraphAgent", "HybridAgent"):
        base = subprocess.run(["git", "show", f"{BASE_COMMIT}:model/{agent}.py"], cwd=SRC,
                              capture_output=True, check=True).stdout.decode("utf-8")
        for cond, edits in (("before", BEFORE_EDITS), ("after", AFTER_EDITS)):
            text = base
            for label, old, new in edits:
                text = sub1(text, old, new, f"{cond}/{agent}/{label}")
            if cond == "before":
                body = text.split("def _build_answer_prompt")[0]
                assert "hvac_unit_role'" not in body.replace("prop_keys = [k for k in prop_keys if k != \"Fused_ExcelData_hvac_unit_role\"]", "")
            d = OUT / cond
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{agent}.py").write_text(text, encoding="utf-8", newline="\n")
            manifest.append(f"{cond}/{agent}.py sha256={hashlib.sha256(text.encode()).hexdigest()[:16]} "
                            f"edits={[e[0] for e in edits]}")
    head = subprocess.run(["git", "rev-parse", BASE_COMMIT], cwd=SRC, capture_output=True, text=True).stdout.strip()
    (OUT / "MANIFEST.txt").write_text(f"base={BASE_COMMIT} ({head})\n" + "\n".join(manifest) + "\n", encoding="utf-8")
    print("\n".join(manifest))


if __name__ == "__main__":
    main()
