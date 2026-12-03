import json
import random
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
POOL = SRC / "Data/QuestionSets/qset_pool231_s2026/questions.json"
OUT = SRC / "Data/QuestionSets/qset_latency42_from_pool231_s2026"
SEED = 2026


def main():
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    types = sorted({q["type"] for q in pool})
    rng = random.Random(SEED)
    n_rej_total = round(42 * 15 / 33)  # 19
    four_two = set(rng.sample(types, 3 * len(types) - n_rej_total))  # types that get 2 reject questions
    chosen = []
    plan = {}
    for t in types:
        n_rej = 2 if t in four_two else 3
        ans = sorted((q for q in pool if q["type"] == t and not q["must_reject"]), key=lambda q: q["query_id"])
        rej = sorted((q for q in pool if q["type"] == t and q["must_reject"]), key=lambda q: q["query_id"])
        chosen += rng.sample(ans, 6 - n_rej) + rng.sample(rej, n_rej)
        plan[t] = {"answerable": 6 - n_rej, "rejects": n_rej}
    ids = {q["query_id"] for q in chosen}
    out = [dict(q, pair_of=q["pair_of"] if q["pair_of"] in ids else None) for q in pool if q["query_id"] in ids]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "questions.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    import hashlib
    log = {"source": str(POOL.relative_to(SRC)), "source_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
           "seed": SEED, "n": len(out), "plan_per_type": plan, "rejects": sum(q["must_reject"] for q in out),
           "query_ids": [q["query_id"] for q in out], "script": "scripts/build_latency_question_set.py"}
    (OUT / "generation_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: log[k] for k in ("n", "rejects", "plan_per_type")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
