import json
import os
import time

from neo4j import GraphDatabase
from dotenv import load_dotenv

import bim_ontology

load_dotenv()



def load_json(json_path: str) -> list:
    """โหลด elements จาก JSON file"""
    with open(json_path, "r", encoding="utf-8") as f:
        elements = json.load(f)
    print("โหลด JSON สำเร็จ — %d elements" % (len(elements),))
    return elements


def _get_neo4j_driver():
    """สร้าง Neo4j driver จากค่าใน .env"""
    return GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )


def _clear_workspace(session, workspace_id: str) -> None:
    """ลบ node เก่าทั้งหมดของ workspace นี้ออกก่อนสร้างใหม่"""
    result = session.run(
        "MATCH (n {workspace_id: $wid}) DETACH DELETE n RETURN count(n) AS deleted",
        wid=workspace_id,
    )
    deleted = result.single()["deleted"]
    if deleted:
        print("ลบ %d nodes เก่าออก (workspace=%s)" % (deleted, workspace_id))


# ---------------------------------------------------------------------------
# สร้าง Graph แบบ Decomposed
# ---------------------------------------------------------------------------

def build_graph_decomposed(elements: list, workspace_id: str) -> None:
    """
    สร้าง Graph แบบ Decomposed (Exploded Schema)

    แต่ละ element → Asset node เป็นศูนย์กลาง
    Name, Tag, Type, แต่ละ Property แยกออกเป็น node ย่อยของตัวเอง
    Relationship ใช้ชื่อดั้งเดิมจาก IFC schema (ไม่แปลง ไม่ simplify)
    """
    print("สร้าง Graph แบบ Decomposed — %d elements, workspace=%s" % (len(elements), workspace_id))
    t0 = time.monotonic()

    driver = _get_neo4j_driver()
    with driver.session() as session:
        _clear_workspace(session, workspace_id)

        for el in elements:
            gid = el["global_id"]
            wid = workspace_id

            brick = el.get("brick_class", "")

            # Asset node หลัก
            # ifc_type เก็บไว้เป็น reference, brick_class ใช้ query
            session.run(
                """
                MERGE (a:Asset {global_id: $gid, workspace_id: $wid})
                SET a.ifc_type = $ifc_type, a.brick_class = $brick
                """,
                gid=gid, wid=wid, ifc_type=el["ifc_type"], brick=brick,
            )

            # Name node
            if el["name"]:
                session.run(
                    """
                    MATCH (a:Asset {global_id: $gid, workspace_id: $wid})
                    MERGE (n:Name {value: $val, workspace_id: $wid})
                    MERGE (a)-[:NAME]->(n)
                    """,
                    gid=gid, wid=wid, val=el["name"],
                )

            # Tag node
            if el.get("tag"):
                session.run(
                    """
                    MATCH (a:Asset {global_id: $gid, workspace_id: $wid})
                    MERGE (tg:Tag {value: $val, workspace_id: $wid})
                    MERGE (a)-[:TAG]->(tg)
                    """,
                    gid=gid, wid=wid, val=el["tag"],
                )

            # Property nodes — ทุก property ใช้ HAS_PROPERTY เหมือนกัน
            # source บน edge บอกว่ามาจาก ifc หรือ excel
            for prop_key, prop_data in el["properties"].items():
                source = "ifc" if prop_data["relation_type"].startswith("IFC") else "excel"
                session.run(
                    """
                    MATCH (a:Asset {global_id: $gid, workspace_id: $wid})
                    MERGE (p:Property {key: $key, value: $val, workspace_id: $wid})
                    MERGE (a)-[r:HAS_PROPERTY {key: $key}]->(p)
                    SET r.source = $source
                    """,
                    gid=gid, wid=wid, key=prop_key, val=prop_data["value"], source=source,
                )

            # Spatial containment
            if el["spatial_containment"]:
                cgid = el["spatial_containment"]["global_id"]
                rel_type = bim_ontology.normalize_relation_type(
                    el["spatial_containment"]["relation_type"]
                )
                session.run(
                    f"""
                    MERGE (c:Asset {{global_id: $cgid, workspace_id: $wid}})
                    WITH c
                    MATCH (a:Asset {{global_id: $gid, workspace_id: $wid}})
                    MERGE (a)-[:{rel_type}]->(c)
                    """,
                    gid=gid, cgid=cgid, wid=wid,
                )

            # MEP connectivity
            for conn in el["connected_to"]:
                bgid = conn["global_id"]
                rel_type = bim_ontology.normalize_relation_type(conn["relation_type"])
                session.run(
                    f"""
                    MERGE (b:Asset {{global_id: $bgid, workspace_id: $wid}})
                    WITH b
                    MATCH (a:Asset {{global_id: $gid, workspace_id: $wid}})
                    MERGE (a)-[:{rel_type}]->(b)
                    """,
                    gid=gid, bgid=bgid, wid=wid,
                )

    driver.close()
    print("Decomposed graph เสร็จ — %.1fs" % (time.monotonic() - t0,))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(json_path: str, workspace_id: str) -> None:
    """รัน Step 3b: JSON → Neo4j Graph แบบ Decomposed"""
    elements = load_json(json_path)
    build_graph_decomposed(elements, workspace_id)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    workspace = os.path.join(base_dir, "Data", "Chamchuri")

    run(
        json_path=os.path.join(workspace, "debug_json", "unified_data.json"),
        workspace_id="chamchuri_01",
    )
    print("สร้าง Decomposed Graph เสร็จแล้ว")
