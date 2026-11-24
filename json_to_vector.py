import argparse
import json
import time
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential

import vector_campus

load_dotenv()
gemini_api_key = os.getenv("Gemini_key")

# google-genai special-cases this model: Models.embed_content() does
# `if 'gemini-embedding-2' in model: contents = t.t_contents(contents)`, which folds a
# list of texts into ONE multi-part content instead of batching them independently (the
# way models like text-embedding-004 do — see that method's own docstring example).
# Empirically confirmed: passing 1/2/3/5/10/20/50/100 texts in one call to
# gemini-embedding-2 always returns exactly 1 (occasionally 2) embeddings back, not one
# per text. So each document has to be embedded with its own API call.
EMBED_WORKERS = 8
CHECKPOINT_EVERY = 2000


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=60))
def _embed_one(embedding: GoogleGenerativeAIEmbeddings, text: str) -> list[float]:
    # A single-item list still goes through the same t_contents() merge, but merging
    # one item is a no-op, so this returns the correct single embedding for `text`.
    return embedding.embed_documents([text])[0]


def load_json(json_path: str) -> list:
    with open(json_path, "r", encoding="utf-8") as f:
        elements = json.load(f)
    print(f"Loaded {len(elements)} elements from {json_path}")
    return elements


def _element_to_document(element: dict, workspace_id: str | None = None) -> Document | None:
    meta = element.get("metadata", {})
    props = element.get("properties", {})
    name = meta.get("name", "")
    
    if not name and not props:
        return None

    parts = []

    if name:
        parts.append(f"Name: {name}")

    tag = meta.get("tag", "")
    if tag:
        parts.append(f"Tag: {tag}")

    ifc_type = meta.get("ifc_type", "")
    if ifc_type:
        parts.append(f"IFC Type: {ifc_type}")

    brick = meta.get("brick_class", "")
    if brick:
        parts.append(f"Brick Class: {brick}")

    for rel in element.get("relationships", []):
        target_name = rel.get("target_name", "Unknown")
        target_type = rel.get("target_type", "Unknown")
        
        if rel.get("edge_type") == "CONTAINED_IN":
            parts.append(f"Located in: {target_name} ({target_type})")
        elif rel.get("edge_type") == "CONNECTED_TO":
            parts.append(f"Connected to: {target_name} ({target_type})")

    if props:
        prop_strings = []
        for pset_name, pset_data in props.items():
            for k, v in pset_data.items():
                if v:
                    prop_strings.append(f"{k}: {v}")
        
        if prop_strings:
            parts.append(" | ".join(prop_strings))

    content = " | ".join(parts)

    return Document(
        page_content=content,
        metadata={
            "global_id": element.get("global_id", ""),
            "ifc_type": ifc_type,
            "brick_class": brick,
            "name": name,
            "tag": tag,
            **({"workspace_id": workspace_id} if workspace_id else {}),
        },
    )


def _embed_all(embedding: GoogleGenerativeAIEmbeddings, docs: list, workers: int,
                checkpoint_every: int, checkpoint_cb) -> tuple[list, list]:
    """Embeds every doc's page_content with its own API call (see EMBED_WORKERS
    comment above for why), `workers` at a time. Returns (vectors, failed_indices) —
    vectors[i] is None for any doc that still failed after retries, so a handful of bad
    inputs don't take down a multi-hour run; failures are reported, not silently
    dropped."""
    n = len(docs)
    vectors: list = [None] * n
    failed = []
    completed = 0
    lock = threading.Lock()

    def work(i):
        try:
            return i, _embed_one(embedding, docs[i].page_content)
        except Exception as e:
            print(f"  [WARN] doc {i} (global_id={docs[i].metadata.get('global_id')}) "
                  f"failed after retries: {e}")
            return i, None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(work, i) for i in range(n)]
        for future in as_completed(futures):
            i, vec = future.result()
            vectors[i] = vec
            if vec is None:
                failed.append(i)
            with lock:
                completed += 1
                if completed % 200 == 0 or completed == n:
                    print(f"Embedded {completed}/{n} ({len(failed)} failed so far)")
                if checkpoint_cb and completed % checkpoint_every == 0:
                    checkpoint_cb(vectors, completed)

    return vectors, failed


def build_vector_store(elements: list, output_path: str, workers: int = EMBED_WORKERS,
                        checkpoint_every: int = CHECKPOINT_EVERY, limit: int | None = None,
                        workspace_id: str | None = None) -> None:
    vector_campus.check_output_path(output_path)  # กันทุกทางที่เรียก (รวม data_pipeline.py) ไม่ให้ทับ store ของ paper/store เดิม
    embedding = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2",
        google_api_key=gemini_api_key
    )

    docs = []
    skipped = 0
    for el in elements:
        doc = _element_to_document(el, workspace_id)
        if doc:
            docs.append(doc)
        else:
            skipped += 1

    if limit is not None:
        docs = docs[:limit]

    if not docs:
        print("No documents to embed")
        return

    print(f"Embedding {len(docs)} documents individually (gemini-embedding-2 does not "
          f"support multi-doc batching — see comment above EMBED_WORKERS), "
          f"{workers} parallel workers (Skipped {skipped} elements with no content)...")
    t0 = time.monotonic()

    def checkpoint(vectors, completed):
        pairs = [(docs[i].page_content, vectors[i]) for i in range(len(docs)) if vectors[i] is not None]
        metadatas = [docs[i].metadata for i in range(len(docs)) if vectors[i] is not None]
        vdb = FAISS.from_embeddings(pairs, embedding, metadatas=metadatas)
        Path(output_path).mkdir(parents=True, exist_ok=True)
        vdb.save_local(output_path)
        print(f"  checkpoint saved at {completed}/{len(docs)} docs -> {output_path} "
              f"({time.monotonic() - t0:.1f}s elapsed)")

    vectors, failed = _embed_all(embedding, docs, workers, checkpoint_every, checkpoint)

    text_embeddings = [(docs[i].page_content, vectors[i]) for i in range(len(docs)) if vectors[i] is not None]
    metadatas = [docs[i].metadata for i in range(len(docs)) if vectors[i] is not None]

    if not text_embeddings:
        print("All documents failed to embed — nothing to save.")
        return

    vectordb = FAISS.from_embeddings(text_embeddings, embedding, metadatas=metadatas)
    Path(output_path).mkdir(parents=True, exist_ok=True)
    vectordb.save_local(output_path)

    dim = vectordb.index.d
    print(f"Saved FAISS vector store to {output_path} ({time.monotonic() - t0:.1f}s) — "
          f"{len(text_embeddings)}/{len(docs)} docs embedded (dim={dim}), "
          f"{len(failed)} failed permanently.")
    if failed:
        print(f"  Failed doc indices: {failed[:50]}{' ...' if len(failed) > 50 else ''}")


def run(json_path: str, output_path: str, workers: int = EMBED_WORKERS,
        checkpoint_every: int = CHECKPOINT_EVERY, limit: int | None = None, workspace_id: str | None = None) -> None:
    elements = load_json(json_path)
    build_vector_store(elements, output_path, workers=workers,
                        checkpoint_every=checkpoint_every, limit=limit, workspace_id=workspace_id)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    workspace = os.path.join(base_dir, "Data", "Chamchuri")

    parser = argparse.ArgumentParser(description="Build the Chamchuri FAISS vector store")
    parser.add_argument("--json-path", default=os.path.join(workspace, "debug_json", "unified_data.json"))
    parser.add_argument("--output-path", required=True,
                        help="ต้องระบุทุกครั้ง · ต้องเป็น path ใหม่ (ห้ามเป็น store ของ paper หรือ store ที่มีอยู่)")
    parser.add_argument("--workspace-id", default=None, help="ใส่เป็น metadata workspace_id ทุก chunk")
    parser.add_argument("--append-to", default=None,
                        help="store รวมต้นทาง: embed อาคารนี้ไว้ที่ <output-path>_part_<ws> แล้วเขียน store รวมใหม่ที่ "
                             "--output-path = ต้นทาง + อาคารนี้ (store รวมต้นทางไม่ถูกแก้)")
    parser.add_argument("--workers", type=int, default=EMBED_WORKERS,
                         help="Parallel embed_content() calls in flight (default: %(default)s)")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY,
                         help="Save a partial index to --output-path every N embedded docs (default: %(default)s)")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only embed the first N documents — for a quick end-to-end smoke test")
    args = parser.parse_args()

    if args.append_to:
        assert args.workspace_id, "--append-to ต้องใส่ --workspace-id"
        vector_campus.check_output_path(args.output_path)
        if args.workspace_id in vector_campus.load_manifest(args.append_to)["workspaces"]:
            raise SystemExit(f"{args.workspace_id} มีใน {args.append_to} อยู่แล้ว")
        part = args.output_path.rstrip("/\\") + f"_part_{args.workspace_id}"
        run(args.json_path, part, args.workers, args.checkpoint_every, args.limit, args.workspace_id)
        vector_campus.append_building(args.append_to, args.workspace_id, part, args.output_path)
    else:
        run(args.json_path, args.output_path, args.workers, args.checkpoint_every, args.limit, args.workspace_id)
    print("Vector Store build complete")