"""
ทดสอบ vector store รวม (vector_campus.py) ก่อนใช้กับ agent — ไม่เรียก embedding API ไม่เรียก LLM

  python tests/test_vector_campus.py [--campus Data/Campus/vector_store] [--scratch <dir>] [--skip-append]

1) จำนวน: ntotal = 127,300 · ต่ออาคาร = ntotal ของ store ต้นทาง · docstore/id_map ครบ · workspace_id ตรงช่วง
2) เนื้อหา: vector ในช่วงของแต่ละอาคาร = reconstruct ของต้นทางทุกบิต · page_content + metadata เดิม 5 field ตรงทุก chunk
3) ตึกเดียว: คำค้น = vector ที่มีอยู่ (สุ่มอาคารละ 300 จากอาคารนั้น + 100 จากอาคารอื่น, seed 2026) · k = 10, 25, 50
   ค้นทีละคำค้น (nq = 1 แบบที่ agent ค้นจริง) · (id ของ store รวม − start) และระยะทางต้องตรงกับ store แยกทุกตำแหน่งตามลำดับ
   + เทียบผ่าน LangChain FAISS.load_local(store แยก).similarity_search_with_score_by_vector (ทางเดียวกับ retriever เดิม) 50 คำค้นต่ออาคาร
4) หลายตึก: ทุกผลอยู่ในอาคารที่เลือก และระยะทาง top-k = ค่าที่คำนวณตรงด้วย numpy บนชุด id ที่เลือก (100 คำค้นต่อชุด)
   (01 กับ 02 มี vector ซ้ำกันจริง จึงเทียบระยะทาง ไม่เทียบ id เมื่อเสมอกัน)
5) append: build 01+02 ลง scratch แล้ว append 03 ต้องเท่ากับ store รวม 3 อาคารทุก vector/chunk/ช่วง
6) ตัวกัน: เขียนลง store ของ paper / path ที่มี store / append อาคารที่มีอยู่ / ใช้ store ของ paper เป็นต้นทาง ต้องล้มทุกกรณี
ผล: Results/report2/p6/vector_campus_test.json
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import faiss
import numpy as np

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
import vector_campus as vc  # noqa: E402

SOURCES = {"chamchuri_01": "Data/Chamchuri/vector_store_postfix",
           "chamchuri_02": "Data/SyntheticCampus/chamchuri_02/vector_store",
           "chamchuri_03": "Data/SyntheticCampus/chamchuri_03/vector_store"}
KS = (10, 25, 50)
RES = {"checks": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    RES["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"{'✓' if ok else '✗'} {name}" + (f": {detail}" if detail else ""), flush=True)


class NoEmbed:  # LangChain FAISS.load_local ต้องมี embeddings — ห้ามเรียกจริง
    def embed_query(self, t):
        raise RuntimeError("ห้ามเรียก embedding ใน test")

    def embed_documents(self, t):
        raise RuntimeError("ห้ามเรียก embedding ใน test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campus", default="Data/Campus/vector_store")
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--skip-append", action="store_true")
    a = ap.parse_args()
    cs = vc.CampusStore(SRC / a.campus)
    man = cs.manifest
    rng = np.random.default_rng(2026)

    # ---- 1) จำนวน
    check("ntotal = 127,300", cs.index.ntotal == 127300, str(cs.index.ntotal))
    check("manifest ntotal = index", man["ntotal"] == cs.index.ntotal)
    check("docstore / id_map ครบ", len(cs.docstore._dict) == len(cs.id_map) == cs.index.ntotal)
    src = {}
    for ws, p in SOURCES.items():
        vec, docs, ids = vc._read(SRC / p)
        src[ws] = (faiss.read_index(str(SRC / p / "index.faiss")), vec, docs)
        i = man["workspaces"][ws]
        check(f"{ws}: จำนวน = ต้นทาง", i["count"] == len(docs) == i["source_ntotal"], f"{i['count']} / {len(docs)}")
        check(f"{ws}: sha ต้นทางตรง manifest", vc._sha(SRC / p / "index.faiss") == i["source_index_sha256"])
    starts = sorted((i["start"], i["count"]) for i in man["workspaces"].values())
    check("ช่วง id ต่อกันไม่ซ้อน", all(starts[j][0] + starts[j][1] == starts[j + 1][0] for j in range(len(starts) - 1))
          and starts[0][0] == 0 and sum(c for _, c in starts) == cs.index.ntotal, str(starts))

    # ---- 2) เนื้อหา
    for ws, (sidx, vec, docs) in src.items():
        i = man["workspaces"][ws]
        mv = cs.index.reconstruct_n(i["start"], i["count"])
        check(f"{ws}: vector เท่าต้นทางทุกบิต", np.array_equal(mv, vec))
        bad_ws = bad_doc = 0
        for j, d in enumerate(docs):
            md = cs.docstore.search(cs.id_map[i["start"] + j])
            bad_ws += md.metadata.get("workspace_id") != ws
            bad_doc += md.page_content != d.page_content or {k: v for k, v in md.metadata.items() if k != "workspace_id"} != d.metadata
        check(f"{ws}: workspace_id ตรงช่วงทุก chunk", bad_ws == 0, f"ผิด {bad_ws}")
        check(f"{ws}: page_content + metadata เดิมตรงทุก chunk", bad_doc == 0, f"ผิด {bad_doc}")

    # ---- 3) ตึกเดียว
    t0 = time.monotonic()
    single = {}
    for ws, (sidx, vec, docs) in src.items():
        start = man["workspaces"][ws]["start"]
        others = np.vstack([src[w][1] for w in src if w != ws])
        qs = np.vstack([vec[rng.choice(len(vec), 300, replace=False)], others[rng.choice(len(others), 100, replace=False)]])
        mism = {k: 0 for k in KS}
        first = None
        for k in KS:
            for q in qs:
                q1 = q.reshape(1, -1)
                Ds, Is = sidx.search(q1, k)
                got = cs.search(q1, [ws], k)  # ทางที่ agent ใช้ (คืน Document)
                Dm, Im = cs.index.search(q1, k, params=faiss.SearchParameters(sel=cs._selector([ws])))
                ok = np.array_equal(Im[0] - start, Is[0]) and np.array_equal(Dm[0], Ds[0]) and \
                    [d.page_content for _, d, _ in got] == [docs[j].page_content for j in Is[0]] and all(w == ws for w, _, _ in got)
                if not ok:
                    mism[k] += 1
                    if first is None:
                        first = {"k": k, "src_ids": Is[0][:10].tolist(), "campus_ids": (Im[0] - start)[:10].tolist(),
                                 "src_d": Ds[0][:10].tolist(), "campus_d": Dm[0][:10].tolist()}
        single[ws] = {"queries": len(qs), "mismatch": mism, "first_mismatch": first}
        check(f"{ws}: top-k ตึกเดียวตรง store แยกทุกตำแหน่ง ({len(qs)} คำค้น × k {KS})", sum(mism.values()) == 0,
              json.dumps(mism) + ("" if first is None else f" ตัวอย่าง {first}"))
    RES["single_building"] = single
    RES["single_building_seconds"] = round(time.monotonic() - t0, 1)

    from langchain_community.vectorstores import FAISS
    for ws, (sidx, vec, docs) in src.items():
        lc = FAISS.load_local(str(SRC / SOURCES[ws]), NoEmbed(), allow_dangerous_deserialization=True)
        bad = 0
        for q in vec[rng.choice(len(vec), 50, replace=False)]:
            a_ = [(d.page_content, float(s)) for d, s in lc.similarity_search_with_score_by_vector(q.tolist(), k=50)]
            b_ = [(d.page_content, s) for _, d, s in cs.search(q, [ws], 50)]
            bad += a_ != b_
        check(f"{ws}: ตรงกับ LangChain similarity_search ของ store แยก (50 คำค้น, k=50)", bad == 0, f"ไม่ตรง {bad}")

    # ---- 4) หลายตึก
    allv = cs.index.reconstruct_n(0, cs.index.ntotal)
    for sel in (["chamchuri_01", "chamchuri_02"], ["chamchuri_01", "chamchuri_02", "chamchuri_03"], ["chamchuri_02", "chamchuri_03"]):
        ids = cs.ids_of(sel)
        sub = allv[ids]
        bad_ws = bad_d = 0
        for q in allv[rng.choice(len(allv), 100, replace=False)]:
            got = cs.search(q, sel, 50)
            bad_ws += any(w not in sel for w, _, _ in got)
            exact = np.sort(((sub - q) ** 2).sum(1))[:50]
            bad_d += not np.allclose([d for _, _, d in got], exact, rtol=1e-4, atol=1e-3)
        check(f"หลายตึก {'+'.join(s[-2:] for s in sel)}: ผลอยู่ในอาคารที่เลือก", bad_ws == 0, f"ผิด {bad_ws}")
        check(f"หลายตึก {'+'.join(s[-2:] for s in sel)}: ระยะทาง top-50 = คำนวณตรง (100 คำค้น)", bad_d == 0, f"ผิด {bad_d}")
    del allv

    # ---- 6) ตัวกัน (ไม่เขียนอะไร — ต้องล้มตั้งแต่ตรวจ path)
    def must_fail(name, fn):
        try:
            fn()
            check(name, False, "ไม่ล้ม")
        except SystemExit as e:
            check(name, True, str(e)[:120])
    must_fail("ห้ามเขียนลง store ของ paper", lambda: vc.check_output_path(SRC / "Data/Chamchuri/vector_store"))
    must_fail("ห้ามเขียนลง store ใน archive", lambda: vc.check_output_path(SRC / "Data/Chamchuri/archive/pre-planB_2026-10-01/vector_store"))
    must_fail("ห้ามเขียนทับ store รวมที่มีอยู่", lambda: vc.check_output_path(SRC / a.campus))
    must_fail("ห้ามเขียนทับ store แยกที่มีอยู่", lambda: vc.check_output_path(SRC / SOURCES["chamchuri_02"]))

    # ---- 5) append (เขียนลง scratch เท่านั้น)
    if not a.skip_append:
        sc = Path(a.scratch) if a.scratch else None
        assert sc is not None, "--scratch ต้องระบุ (ห้ามเขียนใน repo)"
        two, three = sc / "campus_01_02", sc / "campus_01_02_03"
        for p in (two, three):
            shutil.rmtree(p, ignore_errors=True)
        must_fail("ใช้ store ของ paper เป็นต้นทางไม่ได้", lambda: vc.build([("x", SRC / "Data/Chamchuri/vector_store")], sc / "never"))
        vc.build([(w, SRC / SOURCES[w]) for w in ("chamchuri_01", "chamchuri_02")], two)
        must_fail("append อาคารที่มีอยู่แล้วไม่ได้", lambda: vc.append_building(two, "chamchuri_02", SRC / SOURCES["chamchuri_02"], sc / "never2"))
        m3 = vc.append_building(two, "chamchuri_03", SRC / SOURCES["chamchuri_03"], three)
        c3 = vc.CampusStore(three)
        check("append: ช่วง id เท่า store รวม",
              {w: (i["start"], i["count"]) for w, i in m3["workspaces"].items()} == {w: (i["start"], i["count"]) for w, i in man["workspaces"].items()})
        check("append: vector เท่า store รวมทุกบิต", np.array_equal(c3.index.reconstruct_n(0, c3.index.ntotal), cs.index.reconstruct_n(0, cs.index.ntotal)))
        check("append: docstore เท่า store รวมทุก chunk",
              all(c3.id_map[j] == cs.id_map[j] and c3.docstore.search(c3.id_map[j]).page_content == cs.docstore.search(cs.id_map[j]).page_content
                  and c3.docstore.search(c3.id_map[j]).metadata == cs.docstore.search(cs.id_map[j]).metadata for j in range(cs.index.ntotal)))
        check("append: history บันทึก append", m3["history"][-1]["op"] == "append" and m3["history"][-1]["workspace"] == "chamchuri_03")
        for p in (two, three):
            shutil.rmtree(p, ignore_errors=True)

    RES["failed"] = failed
    RES["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = SRC / "Results/report2/p6/vector_campus_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nไม่ผ่าน {failed} · ผล {out.relative_to(SRC)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
