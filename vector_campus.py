"""
Vector store รวมหลายอาคาร: store เดียว ทุก chunk มี metadata workspace_id — ไม่ใช่ agent
ไฟล์: index.faiss + index.pkl (รูปแบบ LangChain FAISS.save_local) + campus_manifest.json (ช่วง id ต่ออาคาร)
การค้น: กรองใน FAISS ก่อนค้น (IDSelectorBatch ของ id อาคารที่เลือก) แล้วค้นครั้งเดียว k ตัว — ไม่มีการกรองหลังดึง (fetch_k)

  python vector_campus.py build --out Data/Campus/vector_store \
      chamchuri_01=Data/Chamchuri/vector_store_postfix \
      chamchuri_02=Data/SyntheticCampus/chamchuri_02/vector_store \
      chamchuri_03=Data/SyntheticCampus/chamchuri_03/vector_store
  python vector_campus.py info Data/Campus/vector_store

ใช้ vector เดิม (reconstruct_n) ไม่ embed ใหม่ · store ต้นทางไม่ถูกแก้ · ห้ามเขียนลง store ของ paper หรือ path ที่มี store อยู่แล้ว
เพิ่มอาคารใหม่: json_to_vector.py --append-to <store รวมเดิม> --workspace-id <ws> --output-path <store รวมใหม่>
"""

import argparse
import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.documents import Document

SRC = Path(__file__).resolve().parent
MANIFEST = "campus_manifest.json"
PROTECTED = [SRC / "Data/Chamchuri/vector_store", SRC / "Data/Chamchuri/archive/pre-planB_2026-10-01/vector_store"]


def check_output_path(out) -> Path:
    """ห้ามเขียนลง store ของ paper · ห้ามเขียนทับ store ที่มีอยู่แล้ว"""
    out = Path(out).resolve()
    if any(out == p.resolve() for p in PROTECTED):
        raise SystemExit(f"ห้ามเขียนลง store ของ paper: {out}")
    if (out / "index.faiss").exists() or (out / "index.pkl").exists():
        raise SystemExit(f"มี store อยู่แล้วที่ {out} — ใช้ path ใหม่")
    return out


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _read(path):
    """store แบบ LangChain → (vectors (n, d) float32, docs ตามลำดับ id, docstore id ตามลำดับ)"""
    path = Path(path)
    idx = faiss.read_index(str(path / "index.faiss"))
    if not isinstance(idx, faiss.IndexFlatL2):
        raise SystemExit(f"{path}: ต้องเป็น IndexFlatL2 (ได้ {type(idx).__name__})")
    with open(path / "index.pkl", "rb") as f:
        docstore, id_map = pickle.load(f)
    order = [id_map[i] for i in range(idx.ntotal)]
    return idx.reconstruct_n(0, idx.ntotal), [docstore.search(i) for i in order], order


def _write(out: Path, segments, history) -> dict:
    """segments: [(ws, vectors, docs, ids, source_info)] → store ใหม่ที่ out (เรียกหลัง check_output_path เท่านั้น)"""
    dims = {s[1].shape[1] for s in segments}
    assert len(dims) == 1, f"dim ไม่เท่ากัน {dims}"
    out.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatL2(dims.pop())
    store, id_map, info, pos = {}, {}, {}, 0
    for ws, vec, docs, ids, src in segments:
        assert ws not in info, f"{ws} ซ้ำ"
        assert len(vec) == len(docs) == len(ids)
        index.add(np.ascontiguousarray(vec, dtype="float32"))
        for i, (d, oid) in enumerate(zip(docs, ids)):
            nid = oid if str(oid).startswith(f"{ws}/") else f"{ws}/{oid}"
            store[nid] = Document(page_content=d.page_content, metadata={**d.metadata, "workspace_id": ws})
            id_map[pos + i] = nid
        info[ws] = {"start": pos, "count": len(docs), **src}
        pos += len(docs)
    assert len(store) == index.ntotal, "docstore id ซ้ำ"
    faiss.write_index(index, str(out / "index.faiss"))
    with open(out / "index.pkl", "wb") as f:
        pickle.dump((InMemoryDocstore(store), id_map), f)
    man = {"format": 1, "metric": "L2", "dim": index.d, "ntotal": index.ntotal,
           "created_at": datetime.now().isoformat(timespec="seconds"), "workspaces": info, "history": history,
           "index_sha256": _sha(out / "index.faiss")}
    (out / MANIFEST).write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return man


def _src_info(p, n) -> dict:
    return {"source": Path(p).resolve().relative_to(SRC).as_posix() if Path(p).resolve().is_relative_to(SRC) else str(p),
            "source_index_sha256": _sha(Path(p) / "index.faiss"), "source_ntotal": n}


def build(sources, out) -> dict:
    """sources: [(ws, path ของ store แยกอาคาร)] → store รวมใหม่ (ไม่แก้ store ต้นทาง)"""
    out = check_output_path(out)
    segs = []
    for ws, p in sources:
        if any(Path(p).resolve() == q.resolve() for q in PROTECTED):
            raise SystemExit(f"ไม่ใช้ store ของ paper เป็นต้นทาง: {p}")
        vec, docs, ids = _read(p)
        segs.append((ws, vec, docs, ids, _src_info(p, len(docs))))
    return _write(out, segs, [{"op": "build", "workspaces": [w for w, _ in sources],
                               "at": datetime.now().isoformat(timespec="seconds")}])


def load_manifest(path) -> dict:
    p = Path(path) / MANIFEST
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"workspaces": {}}


def append_building(campus, ws, building_store, out) -> dict:
    """store รวมเดิม + อาคารใหม่ (store แยกที่ embed แล้ว) → store รวมใหม่ที่ out (store รวมเดิมไม่ถูกแก้)"""
    out = check_output_path(out)
    man = load_manifest(campus)
    if not man["workspaces"]:
        raise SystemExit(f"{campus} ไม่ใช่ store รวม (ไม่มี {MANIFEST})")
    if ws in man["workspaces"]:
        raise SystemExit(f"{ws} มีใน {campus} อยู่แล้ว")
    vec, docs, ids = _read(campus)
    segs = []
    for w, i in sorted(man["workspaces"].items(), key=lambda x: x[1]["start"]):
        a, b = i["start"], i["start"] + i["count"]
        segs.append((w, vec[a:b], docs[a:b], ids[a:b], {k: v for k, v in i.items() if k not in ("start", "count")}))
    v2, d2, i2 = _read(building_store)
    segs.append((ws, v2, d2, i2, _src_info(building_store, len(d2))))
    return _write(out, segs, man["history"] + [{"op": "append", "workspace": ws, "from_campus": str(campus),
                                                "at": datetime.now().isoformat(timespec="seconds")}])


class CampusStore:
    """โหลดครั้งเดียว (index + docstore + manifest) แล้วค้นด้วยตัวกรองอาคาร"""

    def __init__(self, path):
        self.path = Path(path)
        self.index = faiss.read_index(str(self.path / "index.faiss"))
        with open(self.path / "index.pkl", "rb") as f:
            self.docstore, self.id_map = pickle.load(f)
        self.manifest = load_manifest(self.path)
        self._sel = {}

    def workspaces(self) -> set:
        return set(self.manifest["workspaces"])

    def ids_of(self, workspace_ids) -> np.ndarray:
        return np.concatenate([np.arange(i["start"], i["start"] + i["count"], dtype="int64")
                               for w, i in sorted(self.manifest["workspaces"].items(), key=lambda x: x[1]["start"])
                               if w in set(workspace_ids)])

    def _selector(self, workspace_ids):
        key = tuple(sorted(set(workspace_ids)))
        if key not in self._sel:
            ids = self.ids_of(key)
            self._sel[key] = (faiss.IDSelectorBatch(ids), ids)  # เก็บ ids ไว้คู่กัน กัน array ถูกเก็บกวาดขณะ selector ยังใช้
        return self._sel[key][0]

    def search(self, qvec, workspace_ids, k: int) -> list:
        """→ [(workspace_id, Document, L2 distance)] เรียงจากใกล้สุด · ค้นครั้งเดียวเฉพาะอาคารที่เลือก"""
        unknown = set(workspace_ids) - self.workspaces()
        assert not unknown, f"ไม่มีใน store รวม: {sorted(unknown)}"
        q = np.asarray(qvec, dtype="float32").reshape(1, -1)
        D, I = self.index.search(q, k, params=faiss.SearchParameters(sel=self._selector(workspace_ids)))
        out = []
        for dist, i in zip(D[0], I[0]):
            if i == -1:
                continue
            d = self.docstore.search(self.id_map[int(i)])
            out.append((d.metadata["workspace_id"], d, float(dist)))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="vector store รวมหลายอาคาร")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("sources", nargs="+", help="ws=path ของ store แยกอาคาร")
    i = sub.add_parser("info")
    i.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "build":
        m = build([tuple(s.split("=", 1)) for s in a.sources], a.out)
        print(json.dumps({k: m[k] for k in ("ntotal", "dim", "workspaces", "index_sha256")}, ensure_ascii=False, indent=1))
    else:
        print(json.dumps(load_manifest(a.path), ensure_ascii=False, indent=1))
