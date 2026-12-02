import json
import os
import re
import time

import ifcopenshell
from neo4j import GraphDatabase
from dotenv import load_dotenv

from bim_rag.config import ROOT
from bim_rag.ingest import ontology

load_dotenv()

_SPATIAL_STRUCTURE_TYPES = {"IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey"}


def load_json(json_path: str) -> list:
    with open(json_path, "r", encoding="utf-8") as f:
        elements = json.load(f)
    print("Loaded %d elements" % (len(elements),))
    return elements

def _get_neo4j_driver():
    return GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )

def _clear_workspace(session, workspace_id: str) -> None:
    result = session.run(
        "MATCH (n {workspace_id: $wid}) DETACH DELETE n RETURN count(n) AS deleted",
        wid=workspace_id,
    )
    deleted = result.single()["deleted"]
    if deleted:
        print("Cleared %d nodes (workspace=%s)" % (deleted, workspace_id))


# spatial tree: (Project)-[:HAS_SITE]->(Site)-[:HAS_BUILDING]->(Building)-[:HAS_STOREY]->(BuildingStorey)
# Read from the IFC IfcRelAggregates, because the JSON only keeps each element's nearest container.

def _decomposed_children(entity) -> list:
    children = []
    for rel in getattr(entity, "IsDecomposedBy", []):
        children.extend(rel.RelatedObjects)
    return children


def _merge_spatial_node(session, workspace_id: str, gid: str, ifc_type: str, role_label: str, name: str) -> None:
    session.run(
        f"""
        MERGE (n:Asset {{global_id: $gid, workspace_id: $wid}})
        SET n.name = $name, n.ifc_type = $ifc_type
        SET n:`{role_label}`
        """,
        gid=gid, wid=workspace_id, name=name or "", ifc_type=ifc_type,
    )


def _build_spatial_hierarchy(session, model, workspace_id: str, building_name: str | None = None,
                             exclude_storey_names: frozenset = frozenset()) -> tuple[str | None, set[str]]:
    storey_gids: set[str] = set()
    building_gid: str | None = None

    projects = model.by_type("IfcProject")
    if not projects:
        print("Warning: no IfcProject found — spatial hierarchy will be empty.")
        return None, storey_gids

    project = projects[0]
    project_gid = project.GlobalId
    _merge_spatial_node(session, workspace_id, project_gid, "IfcProject", "Project", project.Name)

    for site in _decomposed_children(project):
        if not site.is_a("IfcSite"):
            continue
        _merge_spatial_node(session, workspace_id, site.GlobalId, "IfcSite", "Site", site.Name)
        session.run(
            """
            MATCH (p:Project {global_id: $pgid, workspace_id: $wid})
            MATCH (s:Site {global_id: $sgid, workspace_id: $wid})
            MERGE (p)-[:HAS_SITE]->(s)
            """,
            pgid=project_gid, sgid=site.GlobalId, wid=workspace_id,
        )

        for building in _decomposed_children(site):
            if not building.is_a("IfcBuilding"):
                continue
            if building_gid is None:
                building_gid = building.GlobalId
            _merge_spatial_node(session, workspace_id, building.GlobalId, "IfcBuilding", "Building", building_name or building.Name)
            session.run(
                """
                MATCH (s:Site {global_id: $sgid, workspace_id: $wid})
                MATCH (b:Building {global_id: $bgid, workspace_id: $wid})
                MERGE (s)-[:HAS_BUILDING]->(b)
                """,
                sgid=site.GlobalId, bgid=building.GlobalId, wid=workspace_id,
            )

            for storey in _decomposed_children(building):
                if not storey.is_a("IfcBuildingStorey") or storey.Name in exclude_storey_names:
                    continue
                storey_gids.add(storey.GlobalId)
                _merge_spatial_node(session, workspace_id, storey.GlobalId, "IfcBuildingStorey", "BuildingStorey", storey.Name)
                session.run(
                    """
                    MATCH (b:Building {global_id: $bgid, workspace_id: $wid})
                    MATCH (f:BuildingStorey {global_id: $fgid, workspace_id: $wid})
                    MERGE (b)-[:HAS_STOREY]->(f)
                    """,
                    bgid=building.GlobalId, fgid=storey.GlobalId, wid=workspace_id,
                )

    if building_gid is None:
        # no IfcBuilding under any site: add a placeholder so orphan elements have a parent
        building_gid = f"SyntheticBuilding_{workspace_id}"
        _merge_spatial_node(session, workspace_id, building_gid, "IfcBuilding", "Building", "Unassigned Building")
        print("Warning: no IfcBuilding found under the site — using a synthetic Building for orphans.")

    print(
        "Spatial hierarchy built — 1 project, %d storeys under building %s"
        % (len(storey_gids), building_gid)
    )
    return building_gid, storey_gids


# fuzzy id match: compare codes without spaces, hyphens, underscores and case
# ("FCU 5-20" vs "FCU-5-20"). Only tried when there is no exact CONTAINED_IN match.

# parent storey: IFC parts not directly in a storey (curtain wall parts, stair flights, ports,
# openings, ~30k in Chamchuri) take the storey of their IFC parent.
# Checked on Chamchuri: all 29,561 resolve, 99.7% agree with a height check.

def ifc_parent_storey(entity, depth: int = 0):
    """Storey of the element, directly or through its IFC parent."""
    for r in getattr(entity, "ContainedInStructure", None) or []:
        if r.RelatingStructure.is_a("IfcBuildingStorey"):
            return r.RelatingStructure
    if depth > 6:
        return None
    for attr, get in (("Decomposes", lambda r: r.RelatingObject), ("Nests", lambda r: r.RelatingObject),
                      ("ContainedIn", lambda r: r.RelatedElement if r.is_a("IfcRelConnectsPortToElement") else None),
                      ("VoidsElements", lambda r: r.RelatingBuildingElement), ("FillsVoids", lambda r: r.RelatingOpeningElement)):
        for r in getattr(entity, attr, None) or []:
            parent = get(r)
            if parent is not None:
                return ifc_parent_storey(parent, depth + 1)
    return None


def _fuzzy_key(value: str) -> str:
    return re.sub(r"[\s\-_]+", "", str(value)).lower()


def _is_code_like(value: str) -> bool:
    return len(value) >= 4 and bool(re.search(r"\d", value))


def _identifying_strings(el: dict) -> list[str]:
    meta = el["metadata"]
    if not meta.get("excel_fused"):
        return []
    candidates = [meta.get("name", ""), meta.get("tag", "")]
    excel_props = el.get("properties", {}).get("Fused_ExcelData", {})
    for key in ("ac_id", "acu_id", "camera_id", "lift_id", "equipment_name"):
        if key in excel_props:
            candidates.append(excel_props[key])
    return [c for c in candidates if c and _is_code_like(c)]


def _find_storey_gid(el: dict, storey_gids: set[str]) -> str | None:
    """The storey this element is directly CONTAINED_IN, if any."""
    for rel in el.get("relationships", []):
        if rel["edge_type"] == "CONTAINED_IN" and rel["target_id"] in storey_gids:
            return rel["target_id"]
    return None


def _build_fuzzy_storey_index(elements: list, storey_gids: set[str]) -> dict[str, str]:
    index: dict[str, str] = {}
    for el in elements:
        storey_gid = _find_storey_gid(el, storey_gids)
        if not storey_gid:
            continue
        for s in _identifying_strings(el):
            index[_fuzzy_key(s)] = storey_gid
    return index


def build_graph_consolidated(elements: list, workspace_id: str, ifc_path: str, building_name: str | None = None,
                             exclude_storey_names: frozenset = frozenset()) -> None:
    print("Building graph: %d elements, workspace=%s" % (len(elements), workspace_id))
    t0 = time.monotonic()

    model = ifcopenshell.open(ifc_path)

    driver = _get_neo4j_driver()
    with driver.session() as session:
        _clear_workspace(session, workspace_id)

        building_gid, storey_gids = _build_spatial_hierarchy(session, model, workspace_id, building_name, exclude_storey_names)
        fuzzy_index = _build_fuzzy_storey_index(elements, storey_gids)

        linked_count = 0
        rescued_count = 0
        parent_count = 0
        unassigned_count = 0

        for el in elements:
            gid = el["global_id"]
            meta = el["metadata"]

            flat_props = {
                "global_id": gid,
                "workspace_id": workspace_id,
                "name": meta["name"],
                "tag": meta.get("tag", ""),
                "ifc_type": meta["ifc_type"],
                "brick_class": meta.get("brick_class", ""),
                "excel_fused": meta["excel_fused"],
            }
            if building_name and gid == building_gid:
                flat_props["name"] = building_name  # keep the synthetic name set above

            for pset_name, props_dict in el.get("properties", {}).items():
                safe_pset = pset_name.replace(".", "_").replace(" ", "_")
                for prop_key, prop_val in props_dict.items():
                    safe_prop = prop_key.replace(".", "_").replace(" ", "_")
                    flat_props[f"{safe_pset}_{safe_prop}"] = prop_val

            # label from ifc_type (spaces removed) so Neo4j can colour nodes by type
            ifc_label = str(meta.get("ifc_type", "Unknown")).strip()

            # MERGE on global_id/workspace_id only, then SET the label. Putting the label in the
            # MERGE would create a duplicate node when the spatial pass already made it.
            session.run(
                f"""
                MERGE (a:Asset {{global_id: $gid, workspace_id: $wid}})
                SET a += $props
                SET a:`{ifc_label}`
                """,
                gid=gid, wid=workspace_id, props=flat_props,
            )

            for rel in el.get("relationships", []):
                if rel["edge_type"] == "CONTAINED_IN":
                    continue  # spatial containment is handled below, not as a raw edge
                target_id = rel["target_id"]
                edge_type = rel["edge_type"]

                # (t:Asset) still matches here, the parent node always exists
                session.run(
                    f"""
                    MERGE (t:Asset {{global_id: $target_id, workspace_id: $wid}})
                    WITH t
                    MATCH (a:Asset {{global_id: $gid, workspace_id: $wid}})
                    MERGE (a)-[:{edge_type}]->(t)
                    """,
                    gid=gid, target_id=target_id, wid=workspace_id,
                )

            # attach every element to its storey, or to the building's unassigned bucket.
            # Project/Site/Building/Storey are already linked above.
            if ifc_label in _SPATIAL_STRUCTURE_TYPES:
                continue

            storey_gid = _find_storey_gid(el, storey_gids)
            if storey_gid is None and meta["ifc_type"] != "ExcelDataOnly":
                # not directly contained: use its IFC parent's storey
                try:
                    parent_storey = ifc_parent_storey(model.by_guid(gid))
                except RuntimeError:  # gid not in this IFC file
                    parent_storey = None
                if parent_storey is not None and parent_storey.GlobalId in storey_gids:
                    storey_gid = parent_storey.GlobalId
                    parent_count += 1
            if storey_gid is None:
                # try a fuzzy id match before giving up
                for candidate in _identifying_strings(el):
                    storey_gid = fuzzy_index.get(_fuzzy_key(candidate))
                    if storey_gid:
                        rescued_count += 1
                        break

            if storey_gid:
                linked_count += 1
                session.run(
                    """
                    MATCH (f:BuildingStorey {global_id: $fgid, workspace_id: $wid})
                    MATCH (a:Asset {global_id: $gid, workspace_id: $wid})
                    MERGE (f)-[:CONTAINS_ELEMENT]->(a)
                    """,
                    fgid=storey_gid, gid=gid, wid=workspace_id,
                )
            else:
                unassigned_count += 1
                session.run(
                    """
                    MATCH (b:Building {global_id: $bgid, workspace_id: $wid})
                    MATCH (a:Asset {global_id: $gid, workspace_id: $wid})
                    MERGE (b)-[:CONTAINS_UNASSIGNED_ELEMENT]->(a)
                    """,
                    bgid=building_gid, gid=gid, wid=workspace_id,
                )

    driver.close()
    print(
        "Graph build complete in %.1fs — %d elements on a real storey (%d via IFC parent, %d via fuzzy "
        "rescue), %d unassigned to the building"
        % (time.monotonic() - t0, linked_count, parent_count, rescued_count, unassigned_count)
    )

def run(json_path: str, workspace_id: str, ifc_path: str, building_name: str | None = None,
        exclude_storey_names: frozenset = frozenset()) -> None:
    elements = load_json(json_path)
    build_graph_consolidated(elements, workspace_id, ifc_path, building_name, exclude_storey_names)

if __name__ == "__main__":
    base_dir = str(ROOT)
    workspace = os.path.join(base_dir, "Data", "Chamchuri")

    run(
        json_path=os.path.join(workspace, "debug_json", "unified_data.json"),
        workspace_id="chamchuri_01",
        ifc_path=os.path.join(workspace, "As-is BIM Model_CEN088_RVT24.ifc"),
    )
