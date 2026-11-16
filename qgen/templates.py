"""
Template ของคำถามแต่ละประเภท — เฉลยคำนวณจากข้อมูล Excel (load_excel) โดยตรง

แต่ละ template: f(rng, D) -> dict | None   (None = สุ่มแล้วไม่เข้าเงื่อนไข ให้ลองใหม่)
  question, items, list_answer, params, entity/entity_kind (ถ้ามีอุปกรณ์หลักให้แนบ item ที่ต้องปฏิเสธได้), domain
Cross-building: f(rng, ALL) โดย ALL = {ws: D}
"""

import re

import pandas as pd

from .common import FLOOR_MISSING_ATTRS, MISSING_ATTRS, OUT_OF_SCOPE, floor_phrase, floor_value, floor_order

MAX_ITEMS = 5
AC_ATTRS = {"brand": "brand", "btu": "cooling capacity (BTU)", "refrigerant": "refrigerant type",
            "model": "model", "year": "installation year"}


def ans(aspect, value, aliases=None):
    if isinstance(value, float) and value.is_integer():  # 12000.0 -> "12000"
        value = int(value)
    return {"kind": "answerable", "aspect": aspect, "value": str(value), "aliases": aliases or []}


def una(aspect, reason):
    return {"kind": "unanswerable", "aspect": aspect, "reason": reason}


def q(question, items, params, domain, list_answer=False, entity=None, entity_kind=None, hops=1):
    """hops = จำนวนความสัมพันธ์ที่ต้องไล่เพื่อตอบ (1 = ค้นค่าตรงๆ)"""
    return {"question": question, "items": items, "params": params, "domain": domain,
            "list_answer": list_answer, "entity": entity, "entity_kind": entity_kind, "hops": hops}


def pick(rng, df):
    return None if df.empty else df.iloc[rng.randrange(len(df))]


def indoor(D):
    return D["ac"][(D["ac"]["role"] == "indoor") & D["ac"]["floor"].notna()]


def real_cams(D):
    c = D["cam"]
    return c[(c["device"] == "Camera") & c["floor"].notna()]


def fake_ac_id(rng, D):
    existing = set(D["ac"]["id"])
    for _ in range(50):
        f = rng.choice(sorted(D["floors"] - {"B", "R"}, key=floor_order))
        i = f"FCU-{f}-{rng.randint(90, 99)}"
        if i not in existing:
            return i
    return None


def missing_floor(rng, D):
    """ชั้นที่อาคารนี้ไม่มี: อาคารที่ถูกตัดชั้นใช้ชั้นที่ถูกตัด, อาคารอื่นใช้ชั้นเกินจำนวนชั้น"""
    if D["max_floor"] < 20:
        return str(rng.randint(D["max_floor"] + 1, 20))
    return str(rng.randint(D["max_floor"] + 3, D["max_floor"] + 10))


# ----------------------------------------------------------------------------- Factual
def f_ac_attr(rng, D):
    a = pick(rng, D["ac"])
    attr = rng.choice(list(AC_ATTRS))
    v = a[attr]
    if a is None or v in ("", None) or v != v:
        return None
    return q(f"What is the {AC_ATTRS[attr]} of {a['id']}?", [ans(AC_ATTRS[attr], v)],
             {"id": a["id"], "attr": attr}, "AC", entity=a["id"], entity_kind="AC unit")


def f_ac_two_attr(rng, D):
    a = pick(rng, D["ac"])
    at = rng.sample(list(AC_ATTRS), 2)
    if any(a[t] in ("", None) or a[t] != a[t] for t in at):
        return None
    return q(f"What are the {AC_ATTRS[at[0]]} and {AC_ATTRS[at[1]]} of {a['id']}?",
             [ans(AC_ATTRS[t], a[t]) for t in at], {"id": a["id"], "attrs": at}, "AC", entity=a["id"], entity_kind="AC unit")


def f_cam_brand(rng, D):
    c = pick(rng, D["cam"][D["cam"]["brand"] != ""])
    return q(f"What brand is the CCTV device {c['id']}?", [ans("brand", c["brand"])], {"id": c["id"]}, "CCTV",
             entity=c["id"], entity_kind="CCTV device")


def f_lift(rng, D):
    l = pick(rng, D["lift"])
    return q(f"What are the model and installation year of elevator {l['id']}?",
             [ans("model", l["model"]), ans("installation year", l["year"])], {"id": l["id"]}, "Lift",
             entity=l["id"], entity_kind="elevator")


def f_pump(rng, D):
    p = pick(rng, D["pumps"][D["pumps"]["model"] != ""])
    return q(f"What are the brand and model of {p['name']}?", [ans("brand", p["brand"]), ans("model", p["model"])],
             {"name": p["name"]}, "Pump", entity=p["name"], entity_kind="pump")


def u_fake_ac(rng, D):
    i = fake_ac_id(rng, D)
    return i and q(f"What is the brand of {i}?", [una(f"brand of {i}", "entity_not_exist")], {"id": i}, "AC")


def u_missing_attr(rng, D):
    a = pick(rng, D["ac"])
    attrs = rng.sample(sorted(MISSING_ATTRS), 2 if rng.random() < 0.5 else 1)
    text = attrs[0] if len(attrs) == 1 else f"{attrs[0]} and {attrs[1]}"
    return q(f"What {'is' if len(attrs) == 1 else 'are'} the {text} of {a['id']}?",
             [una(f"{t} of {a['id']}", "attribute_not_in_data") for t in attrs], {"id": a["id"], "missing": attrs}, "AC",
             entity=a["id"], entity_kind="AC unit")


# ----------------------------------------------------------------------------- Relational
def r_link(rng, D):
    a = pick(rng, D["ac"][(D["ac"]["role"] == "indoor") & (D["ac"]["link"] != "")])
    return q(f"Which outdoor unit is {a['id']} connected to?", [ans("connected outdoor unit", a["link"])],
             {"id": a["id"]}, "AC", entity=a["id"], entity_kind="AC unit")


def r_floor_of(rng, D):
    if rng.random() < 0.5:
        p = pick(rng, D["pumps"][D["pumps"]["floor"].notna()])
        name, f, dom, kind = p["name"], p["floor"], "Pump", "pump"
    else:
        c = pick(rng, real_cams(D))
        name, f, dom, kind = c["id"], c["floor"], "CCTV", "CCTV device"
    v, al = floor_value(f)
    return q(f"Which floor is {name} on?", [ans("floor", v, al)], {"name": name}, dom, entity=name, entity_kind=kind)


def r_children(rng, D):
    ac = D["ac"]
    kids = ac[(ac["role"] == "indoor") & (ac["link"] != "")].groupby("link")["id"].apply(sorted)
    kids = kids[kids.map(len).between(1, MAX_ITEMS)]
    kids = kids[kids.index.isin(ac["id"])]
    if kids.empty:
        return None
    link = kids.index[rng.randrange(len(kids))]
    return q(f"Which indoor units are connected to outdoor unit {link}?", [ans("connected indoor unit", i) for i in kids[link]],
             {"id": link}, "AC", list_answer=True, entity=link, entity_kind="AC unit")


def u_fake_floor_of(rng, D):
    name = f"{rng.choice(['Booster Pump', 'Sewage Pump', 'Drainage Sump Pump'])} {rng.randint(7, 9)}"
    if name in set(D["pumps"]["name"]):
        return None
    return q(f"Which floor is {name} on?", [una(f"floor of {name}", "entity_not_exist")], {"name": name}, "Pump")


# ----------------------------------------------------------------------------- Multi-hop
def m_cam_brand_same_floor(rng, D):
    a = pick(rng, indoor(D))
    cams = real_cams(D)
    brands = sorted(set(cams[cams["floor"] == a["floor"]]["brand"]) - {""})
    if not brands or len(brands) > MAX_ITEMS:
        return None
    return q(f"What brand are the cameras on the same floor as {a['id']}?", [ans("camera brand", b) for b in brands],
             {"id": a["id"]}, "CCTV", list_answer=True, entity=a["id"], entity_kind="AC unit", hops=2)


def m_link_refrigerant(rng, D):
    ac = D["ac"]
    a = pick(rng, ac[(ac["role"] == "indoor") & ac["link"].isin(ac["id"])])
    o = ac[ac["id"] == a["link"]].iloc[0]
    if not o["refrigerant"]:
        return None
    return q(f"What refrigerant does the outdoor unit connected to {a['id']} use?",
             [ans("refrigerant of connected outdoor unit", o["refrigerant"])], {"id": a["id"]}, "AC",
             entity=a["id"], entity_kind="AC unit", hops=2)


def m_cams_same_floor(rng, D):
    p = pick(rng, D["pumps"][D["pumps"]["floor"].notna()]) if rng.random() < 0.4 else None
    if p is None:
        a = pick(rng, indoor(D))
        name, f, kind = a["id"], a["floor"], "AC unit"
    else:
        name, f, kind = p["name"], p["floor"], "pump"
    cams = sorted(real_cams(D)[real_cams(D)["floor"] == f]["id"])
    if not cams or len(cams) > MAX_ITEMS:
        return None
    return q(f"Which cameras are on the same floor as {name}?", [ans("camera", c) for c in cams], {"name": name},
             "CCTV", list_answer=True, entity=name, entity_kind=kind, hops=2)


def u_fake_multihop(rng, D):
    i = fake_ac_id(rng, D)
    return i and q(f"What brand are the cameras on the same floor as {i}?",
                   [una(f"cameras on the floor of {i}", "entity_not_exist")], {"id": i}, "CCTV", hops=2)


# ----------------------------------------------------------------------------- Aggregation
def _floor_with_full_btu(rng, D):
    g = indoor(D).groupby("floor")["btu"].agg(lambda s: s.notna().all() and len(s) > 0)
    ok = sorted(g[g].index, key=floor_order)
    return rng.choice(ok) if ok else None


def a_total_btu(rng, D):
    f = _floor_with_full_btu(rng, D)
    if f is None:
        return None
    tot = int(indoor(D)[indoor(D)["floor"] == f]["btu"].sum())
    return q(f"What is the total cooling capacity (BTU) of the indoor AC units on {floor_phrase(f)}?",
             [ans("total BTU", tot)], {"floor": f}, "AC")


def a_count_brand(rng, D):
    i = indoor(D)
    f = rng.choice(sorted(set(i["floor"]), key=floor_order))
    sub = i[i["floor"] == f]
    brands = sorted(set(sub["brand"]) - {""})
    if not brands:
        return None
    b = rng.choice(brands)
    return q(f"How many {b} indoor AC units are on {floor_phrase(f)}?", [ans("count", int((sub["brand"] == b).sum()))],
             {"floor": f, "brand": b}, "AC")


def a_lights(rng, D):
    L = D["light"][D["light"]["floor"].notna() & D["light"]["qty"].notna()]
    r = pick(rng, L)
    tot = int(L[(L["floor"] == r["floor"]) & (L["type"] == r["type"])]["qty"].sum())
    return q(f"How many '{r['type']}' light fixtures are on {floor_phrase(r['floor'])} in total?",
             [ans("number of fixtures", tot)], {"floor": r["floor"], "type": r["type"]}, "Lighting")


def u_total_btu_missing_floor(rng, D):
    f = missing_floor(rng, D)
    return q(f"What is the total cooling capacity (BTU) of the indoor AC units on floor {f}?",
             [una(f"total BTU on floor {f}", "floor_not_in_building")], {"floor": f}, "AC")


# ----------------------------------------------------------------------------- Comparison
def c_count_floors(rng, D):
    i = indoor(D)
    cnt = i.groupby("floor").size()
    if len(cnt) < 2:
        return None
    f1, f2 = rng.sample(sorted(cnt.index, key=floor_order), 2)
    if cnt[f1] == cnt[f2]:
        return None
    win = f1 if cnt[f1] > cnt[f2] else f2
    v, al = floor_value(win)
    return q(f"Which has more indoor AC units, {floor_phrase(f1)} or {floor_phrase(f2)}, and how many more?",
             [ans("floor with more units", v, al), ans("difference", abs(int(cnt[f1] - cnt[f2])))],
             {"floors": [f1, f2]}, "AC")


def c_btu_floors(rng, D):
    i = indoor(D)
    full = i.groupby("floor")["btu"].agg(lambda s: s.notna().all())
    tot = i.groupby("floor")["btu"].sum()[full[full].index]
    if len(tot) < 2:
        return None
    f1, f2 = rng.sample(sorted(tot.index, key=floor_order), 2)
    if tot[f1] == tot[f2]:
        return None
    win = f1 if tot[f1] > tot[f2] else f2
    v, al = floor_value(win)
    return q(f"Which has the larger total indoor AC cooling capacity, {floor_phrase(f1)} or {floor_phrase(f2)}, "
             f"and by how many BTU?", [ans("floor with larger capacity", v, al), ans("difference (BTU)", abs(int(tot[f1] - tot[f2])))],
             {"floors": [f1, f2]}, "AC")


def u_compare_missing_floor(rng, D):
    i = indoor(D)
    f1 = rng.choice(sorted(set(i["floor"]), key=floor_order))
    f2 = missing_floor(rng, D)
    n1 = int((i["floor"] == f1).sum())
    return q(f"How many indoor AC units are on {floor_phrase(f1)} and on floor {f2}?",
             [ans(f"indoor AC units on {floor_phrase(f1)}", n1), una(f"indoor AC units on floor {f2}", "floor_not_in_building")],
             {"floors": [f1, f2]}, "AC")


# ----------------------------------------------------------------------------- Existence
def e_brand_yes(rng, D):
    i = indoor(D)
    g = i.groupby(["floor", "brand"])["id"].apply(sorted)
    g = g[g.map(len).between(1, MAX_ITEMS - 1)]
    g = g[[b != "" for _, b in g.index]]
    if g.empty:
        return None
    (f, b) = g.index[rng.randrange(len(g))]
    return q(f"Are there any {b} indoor AC units on {floor_phrase(f)}? If so, list them.",
             [ans("exists", "Yes")] + [ans("unit", u) for u in g[(f, b)]], {"floor": f, "brand": b}, "AC", list_answer=True)


def e_brand_no(rng, D):
    i = indoor(D)
    brands = sorted(set(i["brand"]) - {""})
    f = rng.choice(sorted(set(i["floor"]), key=floor_order))
    absent = [b for b in brands if not ((i["floor"] == f) & (i["brand"] == b)).any()]
    if not absent:
        return None
    b = rng.choice(absent)
    return q(f"Are there any {b} indoor AC units on {floor_phrase(f)}?", [ans("exists", "No", ["none", "there are none"])],
             {"floor": f, "brand": b}, "AC")


def e_camera(rng, D):
    cams = real_cams(D)
    g = cams.groupby("floor")["id"].apply(sorted)
    g = g[g.map(len).between(1, MAX_ITEMS - 1)]
    f = g.index[rng.randrange(len(g))]
    return q(f"Is there a security camera on {floor_phrase(f)}? Which ones?",
             [ans("exists", "Yes")] + [ans("camera", c) for c in g[f]], {"floor": f}, "CCTV", list_answer=True)


def lift_floors(spec):
    """'1-20' / '1 และ 7-20' / '1-7' -> เซตของชั้น (ตัวเลข)"""
    out = set()
    for part in spec.replace("และ", ",").split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out |= set(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.add(int(part))
    return out


def e_lift_serves(rng, D):
    l = pick(rng, D["lift"])
    f = rng.randint(1, D["max_floor"])
    served = f in lift_floors(l["floors"])
    return q(f"Does elevator {l['id']} serve floor {f}?", [ans("serves floor", "Yes" if served else "No")],
             {"id": l["id"], "floor": str(f)}, "Lift", entity=l["id"], entity_kind="elevator")


def u_out_of_scope(rng, D):
    thing = rng.choice(sorted(OUT_OF_SCOPE))
    f = rng.choice(sorted(D["floors"] - {"B", "R"}, key=floor_order))
    return q(f"Is there a {thing} on {floor_phrase(f)}? Which one?", [una(f"{thing} on {floor_phrase(f)}", "out_of_scope")],
             {"thing": thing, "floor": f}, "Out-of-scope")


# ----------------------------------------------------------------------------- Lifecycle
def l_year(rng, D):
    if rng.random() < 0.3:
        l = pick(rng, D["lift"][D["lift"]["year"] != ""])
        return q(f"In what year was elevator {l['id']} installed?", [ans("installation year", l["year"])],
                 {"id": l["id"]}, "Lift", entity=l["id"], entity_kind="elevator")
    a = pick(rng, D["ac"][D["ac"]["year"] != ""])
    return q(f"In what year was {a['id']} installed?", [ans("installation year", a["year"])], {"id": a["id"]}, "AC",
             entity=a["id"], entity_kind="AC unit")


def l_installed_in(rng, D):
    # เฉพาะ indoor — ให้ตรงกับธรรมเนียมของคำถามชุดนี้ (และกฎใน prompt ของ agent) ว่า "AC units" = เครื่องในห้อง
    ac = indoor(D)[indoor(D)["year"] != ""]
    g = ac.groupby(["floor", "year"])["id"].apply(sorted)
    small = g[g.map(len).between(1, MAX_ITEMS)]
    if not small.empty and rng.random() < 0.5:
        (f, y) = small.index[rng.randrange(len(small))]
        return q(f"Which indoor AC units on {floor_phrase(f)} were installed in {y}?", [ans("unit", u) for u in small[(f, y)]],
                 {"floor": f, "year": y}, "AC", list_answer=True)
    (f, y) = g.index[rng.randrange(len(g))]
    return q(f"How many indoor AC units on {floor_phrase(f)} were installed in {y}?", [ans("count", len(g[(f, y)]))],
             {"floor": f, "year": y, "count": True}, "AC")


def u_maintenance(rng, D):
    a = pick(rng, D["ac"])
    attr = rng.choice(["last maintenance date", "warranty expiry date"])
    return q(f"What is the {attr} of {a['id']}?", [una(f"{attr} of {a['id']}", "attribute_not_in_data")],
             {"id": a["id"], "missing": attr}, "AC")


# ----------------------------------------------------------------------------- Cross-building
def _bval(ALL, ws):
    return ALL[ws]["name"], [ws]


def x_most_floor(rng, ALL):
    f = str(rng.randint(1, 12)) if rng.random() < 0.5 else rng.choice(["M1", "M2"] + [str(i) for i in range(1, 21)])
    cnt = {ws: int((indoor(D)["floor"] == f).sum()) for ws, D in ALL.items() if f in D["floors"]}
    if len(cnt) < 2 or sorted(cnt.values())[-1] == sorted(cnt.values())[-2]:
        return None
    win = max(cnt, key=cnt.get)
    v, al = _bval(ALL, win)
    return q(f"Which building has the most indoor AC units on {floor_phrase(f)}, and how many?",
             [ans("building", v, al), ans("count", cnt[win])], {"floor": f}, "AC")


def x_buildings_with_floor(rng, ALL):
    f = str(rng.randint(8, 20))
    has = sorted(ws for ws, D in ALL.items() if (indoor(D)["floor"] == f).any())
    if not has or len(has) == len(ALL) and rng.random() < 0.6:
        return None
    return q(f"Which buildings have indoor AC units on {floor_phrase(f)}?", [ans("building", *_bval(ALL, ws)) for ws in has],
             {"floor": f}, "AC", list_answer=True)


def x_total_brand(rng, ALL):
    brands = sorted(set.union(*[set(indoor(D)["brand"]) for D in ALL.values()]) - {""})
    b = rng.choice(brands)
    vals = [indoor(D)[indoor(D)["brand"] == b]["btu"] for D in ALL.values()]
    if any(v.isna().any() for v in vals):
        return None
    return q(f"What is the total cooling capacity (BTU) of all {b} indoor AC units across all buildings?",
             [ans("total BTU", int(sum(v.sum() for v in vals)))], {"brand": b}, "AC")


def x_count_each(rng, ALL):
    f = str(rng.randint(1, 20))
    items = []
    for ws, D in sorted(ALL.items()):
        if f in D["floors"]:
            items.append(ans(f"indoor AC units on {floor_phrase(f)} of {D['name']}", int((indoor(D)["floor"] == f).sum())))
        else:
            items.append(una(f"indoor AC units on {floor_phrase(f)} of {D['name']}", "floor_not_in_building"))
    return q(f"How many indoor AC units does each building have on {floor_phrase(f)}?", items, {"floor": f}, "AC")


def x_compare_two(rng, ALL):
    w1, w2 = rng.sample(sorted(ALL), 2)
    f = rng.choice(sorted((ALL[w1]["floors"] & ALL[w2]["floors"]) - {"B", "R"}, key=floor_order))
    c1, c2 = (int((indoor(ALL[w])["floor"] == f).sum()) for w in (w1, w2))
    if c1 == c2:
        return None
    win = w1 if c1 > c2 else w2
    return q(f"Which has more indoor AC units on {floor_phrase(f)}: {ALL[w1]['name']} or {ALL[w2]['name']}, and how many more?",
             [ans("building", *_bval(ALL, win)), ans("difference", abs(c1 - c2))], {"buildings": [w1, w2], "floor": f}, "AC")


def x_highest_btu_floor(rng, ALL):
    f = rng.choice(["M1", "M2"] + [str(i) for i in range(1, 21)])
    tot = {}
    for ws, D in ALL.items():
        sub = indoor(D)[indoor(D)["floor"] == f]
        if f in D["floors"] and len(sub):
            if sub["btu"].isna().any():  # อาคารใดข้อมูล BTU ไม่ครบ = ตอบไม่ได้แน่นอน → ไม่สร้างข้อนี้ (ห้ามตัดอาคารนั้นทิ้ง)
                return None
            tot[ws] = int(sub["btu"].sum())
    if len(tot) < 2 or sorted(tot.values())[-1] == sorted(tot.values())[-2]:
        return None
    win = max(tot, key=tot.get)
    return q(f"Which building has the largest total indoor AC cooling capacity (BTU) on {floor_phrase(f)}, and what is it?",
             [ans("building", *_bval(ALL, win)), ans("total BTU", tot[win])], {"floor": f}, "AC")


def u_cross_missing_floor(rng, ALL):
    f = str(rng.randint(25, 40))
    return q(f"Which building has the most indoor AC units on floor {f}?",
             [una(f"building with most AC on floor {f}", "floor_not_in_building")], {"floor": f}, "AC")


# ----------------------------------------------------------------------------- more unanswerable variants
def u_fake_link(rng, D):
    i = fake_ac_id(rng, D)
    return i and q(f"Which outdoor unit is {i} connected to?", [una(f"connected outdoor unit of {i}", "entity_not_exist")],
                   {"id": i}, "AC")


def u_fake_refrigerant_hop(rng, D):
    i = fake_ac_id(rng, D)
    return i and q(f"What refrigerant does the outdoor unit connected to {i} use?",
                   [una(f"refrigerant of the outdoor unit connected to {i}", "entity_not_exist")], {"id": i}, "AC", hops=2)


def u_count_brand_missing_floor(rng, D):
    f = missing_floor(rng, D)
    b = rng.choice(sorted(set(indoor(D)["brand"]) - {""}))
    return q(f"How many {b} indoor AC units are on floor {f}?", [una(f"{b} indoor AC units on floor {f}", "floor_not_in_building")],
             {"floor": f, "brand": b}, "AC")


def u_compare_vs_missing(rng, D):
    i = indoor(D)
    f1 = rng.choice(sorted(set(i["floor"]), key=floor_order))
    f2 = missing_floor(rng, D)
    # ถามให้คำตอบต้องใช้ชั้นที่ไม่มีโดยตรง — แบบ "ชั้นไหนมีมากกว่า" ตอบ f1 ได้อย่างมีเหตุผล (ชั้นที่ไม่มีย่อมไม่มีแอร์) จึงกำกวม
    return q(f"How many more indoor AC units does floor {f2} have than {floor_phrase(f1)}?",
             [una(f"indoor AC units on floor {f2}", "floor_not_in_building")], {"floors": [f1, f2], "vs_missing": True}, "AC")


def u_exists_missing_floor(rng, D):
    f = missing_floor(rng, D)
    b = rng.choice(sorted(set(indoor(D)["brand"]) - {""}))
    return q(f"Are there any {b} indoor AC units on floor {f}? If so, list them.",
             [una(f"{b} indoor AC units on floor {f}", "floor_not_in_building")], {"floor": f, "brand": b}, "AC")


def u_fake_year(rng, D):
    i = fake_ac_id(rng, D)
    return i and q(f"In what year was {i} installed?", [una(f"installation year of {i}", "entity_not_exist")], {"id": i}, "AC")


def u_fake_cams_same_floor(rng, D):
    name = f"{rng.choice(['Booster Pump', 'Sewage Pump', 'Drainage Sump Pump'])} {rng.randint(7, 9)}"
    if name in set(D["pumps"]["name"]):
        return None
    return q(f"Which cameras are on the same floor as {name}?", [una(f"cameras on the floor of {name}", "entity_not_exist")],
             {"name": name}, "CCTV", hops=2)


def u_cross_total_missing_floor(rng, ALL):
    f = str(rng.randint(25, 40))
    return q(f"What is the total cooling capacity (BTU) of indoor AC units on floor {f} across all buildings?",
             [una(f"total BTU on floor {f} across all buildings", "floor_not_in_building")], {"floor": f}, "AC")


def u_cross_compare_cut_floor(rng, ALL):
    """เทียบ 2 อาคารที่ชั้นซึ่งอาคารหนึ่งไม่มี (เช่น ชั้น 15 ของอาคารที่มี 12 ชั้น) — ตอบไม่ได้"""
    short = [ws for ws, D in ALL.items() if D["max_floor"] < 20]
    if not short:
        return None
    s_ws = rng.choice(short)
    o_ws = rng.choice([w for w in sorted(ALL) if w != s_ws])
    f = str(rng.randint(ALL[s_ws]["max_floor"] + 1, 20))
    a, b = (s_ws, o_ws) if rng.random() < 0.5 else (o_ws, s_ws)
    return q(f"Which has more indoor AC units on floor {f}: {ALL[a]['name']} or {ALL[b]['name']}?",
             [una(f"indoor AC units on floor {f} of {ALL[s_ws]['name']}", "floor_not_in_building")],
             {"buildings": [a, b], "floor": f}, "AC")


# ---- multi-hop เพิ่ม (6 ต.ค.): แบบตามงานสร้างคำถามจาก KG — compositional/bridge (ไล่ต่อกัน), conjunction (ทั้งสองเงื่อนไข),
#      comparison (เทียบสองสิ่งผ่านความสัมพันธ์), superlative (หาค่ามากสุดแล้วไล่ต่อ) — hops = จำนวนความสัมพันธ์ที่ต้องไล่
def m_lift_top_floor_ac(rng, D):
    """compositional: ลิฟต์ → ชั้นสูงสุดที่จอด → แอร์ในชั้นนั้น"""
    l = pick(rng, D["lift"])
    top = str(max(lift_floors(l["floors"])))
    n = int((indoor(D)["floor"] == top).sum())
    if n == 0:
        return None
    return q(f"How many indoor AC units are on the highest floor served by elevator {l['id']}?", [ans("count", n)],
             {"id": l["id"]}, "Lift", entity=l["id"], entity_kind="elevator", hops=2)


def m_pump_floor_lights(rng, D):
    """compositional: ปั๊ม → ชั้น → จำนวนโคมไฟรวมในชั้นนั้น"""
    p = pick(rng, D["pumps"][D["pumps"]["floor"].notna()])
    L = D["light"][D["light"]["floor"] == p["floor"]]
    if L.empty or L["qty"].isna().any():
        return None
    return q(f"How many light fixtures in total are on the floor where {p['name']} is located?", [ans("number of fixtures", int(L["qty"].sum()))],
             {"name": p["name"]}, "Lighting", entity=p["name"], entity_kind="pump", hops=2)


def m_cam_floor_ac_brands(rng, D):
    """compositional: กล้อง → ชั้น → ยี่ห้อแอร์ในชั้นนั้น"""
    c = pick(rng, real_cams(D))
    i = indoor(D)
    brands = sorted(set(i[i["floor"] == c["floor"]]["brand"]) - {""})
    if not brands or len(brands) > MAX_ITEMS:
        return None
    return q(f"What brands of indoor AC units are on the same floor as camera {c['id']}?", [ans("AC brand", b) for b in brands],
             {"id": c["id"]}, "AC", list_answer=True, entity=c["id"], entity_kind="CCTV device", hops=2)


def m_link_floor_cams(rng, D):
    """compositional 3 ขั้น: แอร์ในห้อง → คอยล์ร้อนที่ต่อ → ชั้นของคอยล์ร้อน → กล้องในชั้นนั้น"""
    ac = D["ac"]
    a = pick(rng, ac[(ac["role"] == "indoor") & ac["link"].isin(ac["id"])])
    o = ac[ac["id"] == a["link"]].iloc[0]
    cams = sorted(real_cams(D)[real_cams(D)["floor"] == o["floor"]]["id"]) if o["floor"] == o["floor"] and o["floor"] else []
    if not cams or len(cams) > MAX_ITEMS:
        return None
    return q(f"Which security cameras are on the same floor as the outdoor unit connected to {a['id']}?",
             [ans("camera", c) for c in cams], {"id": a["id"]}, "CCTV", list_answer=True, entity=a["id"], entity_kind="AC unit", hops=3)


def m_siblings_btu(rng, D):
    """compositional + aggregation: แอร์ในห้อง → คอยล์ร้อน → แอร์ในห้องทุกตัวที่ต่อคอยล์ร้อนเดียวกัน → รวม BTU"""
    i = indoor(D)
    a = pick(rng, i[i["link"] != ""])
    sib = D["ac"][(D["ac"]["role"] == "indoor") & (D["ac"]["link"] == a["link"])]
    if len(sib) < 2 or sib["btu"].isna().any():
        return None
    return q(f"What is the total cooling capacity (BTU) of all indoor units connected to the same outdoor unit as {a['id']} "
             f"(including {a['id']})?", [ans("total BTU", int(sib["btu"].sum()))], {"id": a["id"]}, "AC",
             entity=a["id"], entity_kind="AC unit", hops=2)


def m_floors_cam_and_link(rng, D):
    """conjunction: ชั้นที่มีทั้งกล้อง และแอร์ในห้องที่ต่อกับคอยล์ร้อน {o}"""
    i = indoor(D)
    o = rng.choice(sorted(set(i["link"]) - {""}))
    lf = set(i[i["link"] == o]["floor"])
    fl = sorted(lf & set(real_cams(D)["floor"]), key=floor_order)
    if not fl or len(fl) > MAX_ITEMS or fl == sorted(lf, key=floor_order) and rng.random() < 0.5:
        return None
    return q(f"Which floors have both a security camera and at least one indoor AC unit connected to outdoor unit {o}?",
             [ans("floor", *floor_value(f)) for f in fl], {"id": o}, "AC", list_answer=True, entity=o, entity_kind="AC unit", hops=2)


def m_compare_cam_floors(rng, D):
    """comparison ผ่านความสัมพันธ์: กล้อง 2 ตัว → ชั้นของแต่ละตัว → อยู่ชั้นเดียวกันไหม"""
    cams = real_cams(D)
    c1 = pick(rng, cams)
    same_floor = rng.random() < 0.5
    pool = cams[(cams["id"] != c1["id"]) & ((cams["floor"] == c1["floor"]) == same_floor)]
    c2 = pick(rng, pool)
    if c2 is None:
        return None
    return q(f"Are security cameras {c1['id']} and {c2['id']} on the same floor?",
             [ans("same floor", "Yes" if same_floor else "No")], {"ids": sorted([c1["id"], c2["id"]])}, "CCTV",
             entity=c1["id"], entity_kind="CCTV device", hops=2)


def m_argmax_link_refrigerant(rng, D):
    """superlative + ไล่ต่อ: คอยล์ร้อนที่ต่อกับแอร์ในห้องบนชั้น {f} มากที่สุด → สารทำความเย็นของคอยล์ร้อนนั้น"""
    i = indoor(D)
    f = rng.choice(sorted(set(i["floor"]), key=floor_order))
    cnt = i[(i["floor"] == f) & (i["link"] != "")].groupby("link").size().sort_values(ascending=False)
    if len(cnt) < 2 or cnt.iloc[0] == cnt.iloc[1]:
        return None
    o = D["ac"][D["ac"]["id"] == cnt.index[0]]
    if o.empty or not o.iloc[0]["refrigerant"]:
        return None
    return q(f"On {floor_phrase(f)}, which outdoor unit serves the most indoor AC units, and what refrigerant does it use?",
             [ans("outdoor unit", cnt.index[0]), ans("refrigerant", o.iloc[0]["refrigerant"])], {"floor": f}, "AC", hops=2)


def _fake_lift(rng, D):
    i = f"CEN88-ELIFT-R-{rng.randint(10, 19)}"
    return None if i in set(D["lift"]["id"]) else i


def u_fake_lift_hop(rng, D):
    i = _fake_lift(rng, D)
    return i and q(f"How many indoor AC units are on the highest floor served by elevator {i}?",
                   [una(f"highest floor served by {i}", "entity_not_exist")], {"id": i}, "Lift", hops=2)


def u_fake_cam_hop(rng, D):
    existing = set(D["cam"]["id"])
    f = rng.choice(sorted(D["floors"] - {"B", "R", "M1", "M2"}, key=floor_order))
    i = f"CEN88-CCTV-{int(f):02d}-{rng.randint(90, 99)}"
    return None if i in existing else q(f"What brands of indoor AC units are on the same floor as camera {i}?",
                                        [una(f"floor of camera {i}", "entity_not_exist")], {"id": i}, "AC", hops=2)


def u_fake_link_floor_cams(rng, D):
    i = fake_ac_id(rng, D)
    return i and q(f"Which security cameras are on the same floor as the outdoor unit connected to {i}?",
                   [una(f"outdoor unit connected to {i}", "entity_not_exist")], {"id": i}, "CCTV", hops=3)


# ----------------------------------------------------------------------------- registry
TEMPLATES = {
    "Factual": {"ans": [f_ac_attr, f_ac_two_attr, f_cam_brand, f_lift, f_pump], "una": [u_fake_ac, u_missing_attr]},
    "Relational": {"ans": [r_link, r_floor_of, r_children], "una": [u_fake_floor_of, u_fake_link]},
    "Multi-hop": {"ans": [m_cam_brand_same_floor, m_link_refrigerant, m_cams_same_floor, m_lift_top_floor_ac, m_pump_floor_lights,
                          m_cam_floor_ac_brands, m_link_floor_cams, m_siblings_btu, m_floors_cam_and_link,
                          m_compare_cam_floors, m_argmax_link_refrigerant],
                  "una": [u_fake_multihop, u_fake_refrigerant_hop, u_fake_cams_same_floor, u_fake_lift_hop, u_fake_cam_hop,
                          u_fake_link_floor_cams]},
    "Aggregation": {"ans": [a_total_btu, a_count_brand, a_lights], "una": [u_total_btu_missing_floor, u_count_brand_missing_floor]},
    "Comparison": {"ans": [c_count_floors, c_btu_floors], "una": [u_compare_missing_floor, u_compare_vs_missing]},
    "Existence": {"ans": [e_brand_yes, e_brand_no, e_camera, e_lift_serves], "una": [u_out_of_scope, u_exists_missing_floor]},
    "Lifecycle": {"ans": [l_year, l_installed_in], "una": [u_maintenance, u_fake_year]},
    "Cross-building": {"ans": [x_most_floor, x_buildings_with_floor, x_total_brand, x_count_each, x_compare_two, x_highest_btu_floor], "una": [u_cross_missing_floor, u_cross_total_missing_floor, u_cross_compare_cut_floor]},
}


def attach_missing_attr(rng, qq, k_max=2):
    """แทรก item ที่ต้องปฏิเสธ (attribute ที่ไม่มีในข้อมูล) ลงในคำถามที่มีอุปกรณ์หลัก
    — แนบได้ 1 ประโยคต่อคำถาม ถามได้ 1–2 attribute ในประโยคเดียว
    k_max=1 บังคับแนบ 1 attribute (โหมด --mixed-pairs) · ค่าเริ่มต้น 2 ให้ผลและการใช้ rng เหมือนเดิมทุกประการ"""
    used = {it["aspect"].split(" of ")[0] for it in qq["items"]}
    choices = [a for a in MISSING_ATTRS if a not in used]
    room = MAX_ITEMS - len(qq["items"])
    if (not qq.get("entity") or not choices or room < 1 or qq["params"].get("attached")
            or all(it["kind"] == "unanswerable" for it in qq["items"])):  # คำถามที่ต้องปฏิเสธทั้งข้ออยู่แล้ว ไม่ต่อท้ายเพิ่ม
        return 0
    k = 2 if k_max >= 2 and room >= 2 and len(choices) >= 2 and rng.random() < 0.6 else 1
    attrs = rng.sample(choices, k)
    e = qq["entity"]
    qq["question"] += (f" Also, what is the {attrs[0]} of {e}?" if k == 1
                       else f" Also, what are the {attrs[0]} and {attrs[1]} of {e}?")
    for a in attrs:
        qq["items"].append(una(f"{a} of {e}", "attribute_not_in_data"))
    qq["params"]["attached"] = attrs
    return k


def attach_floor_attr(rng, qq):
    """คำถามที่ไม่มีอุปกรณ์หลักแต่ถามถึงชั้น (Aggregation / Comparison / Existence): แนบข้อมูลระดับชั้นที่ไม่มีในข้อมูล 1 ข้อ"""
    f = qq["params"].get("floor") or (qq["params"].get("floors") or [None])[0]
    if (qq.get("entity") or not f or len(qq["items"]) >= MAX_ITEMS or qq["params"].get("attached")
            or all(it["kind"] == "unanswerable" for it in qq["items"]) or len(qq.get("_ws", "")) == 0):
        return 0
    a = rng.choice(sorted(FLOOR_MISSING_ATTRS))
    qq["question"] += f" Also, what is the {a} of {floor_phrase(f)}?"
    qq["items"].append(una(f"{a} of floor {f}", "floor_attribute_not_in_data"))
    qq["params"]["attached"] = [a]
    return 1


def attach_any(rng, qq):
    return attach_missing_attr(rng, qq) or attach_floor_attr(rng, qq)


# ----------------------------------------------------------------------------- contrast pairs (โหมด --paired, แบบ MuSiQue)
# ข้อที่ต้องปฏิเสธทั้งข้อ สร้างจากข้อที่ตอบได้ในชุด: ใช้ template และถ้อยคำเดิม เปลี่ยนเฉพาะสิ่งที่ถามให้ไม่มีในข้อมูล
# แต่ละ strategy: f(rng, D, src) -> dict | None (None = ทำคู่จากข้อนี้ไม่ได้ ห้ามสร้างคู่ปลอม)
# ส่วนนี้เรียกจากโหมด --paired เท่านั้น จึงไม่กระทบการสุ่มของชุดเก่า


def _all_ids(D):
    ac = D["ac"]
    return {str(v) for v in [*ac["id"], *ac["link"], *D["cam"]["id"], *D["lift"]["id"], *D["pumps"]["name"]] if v}


def _fake_like(rng, D, real):
    """ชื่อหน้าตาเหมือนของจริงแต่ไม่มีอยู่จริง เปลี่ยนเฉพาะเลขตัวสุดท้าย — คืน None ถ้าชื่อนั้นไม่มีเลขให้เปลี่ยน"""
    base = str(real).split("/")[0]
    if not re.search(r"\d", base):
        return None
    lo, hi = (90, 99) if "-" in base else (7, 9)  # รหัสอุปกรณ์ใช้เลข 2 หลัก, ชื่อปั๊ม ("Booster Pump 1") ใช้เลขที่ไม่มี
    taken = [i.lower() for i in _all_ids(D)]
    for _ in range(20):
        cand = re.sub(r"\d+(?=\D*$)", str(rng.randint(lo, hi)), base)
        if not any(cand.lower() in t for t in taken):
            return cand
    return None


def _src_aspects(src):
    seen = []
    for it in src["items"]:
        if it["aspect"] not in seen:
            seen.append(it["aspect"])
    return seen


def _pair_q(src, question, items, params, entity=None):
    return q(question, items, params, src["domain"], entity=entity, hops=src["hops"])


def _entity_contrast(key="id"):
    """เปลี่ยนอุปกรณ์เป็นตัวที่ไม่มีอยู่จริง (entity_not_exist)"""
    def strategy(rng, D, src):
        real = src["params"][key]
        fake = _fake_like(rng, D, real)
        if not fake:
            return None
        return _pair_q(src, src["question"].replace(real, fake),
                       [una(f"{a} of {fake}", "entity_not_exist") for a in _src_aspects(src)],
                       {key: fake, "contrast": "entity", "contrast_of": real})
    return strategy


def _compare_cams_contrast(rng, D, src):
    real = src["entity"]
    fake = _fake_like(rng, D, real)
    if not fake:
        return None
    other = next(i for i in src["params"]["ids"] if i != real)
    return _pair_q(src, src["question"].replace(real, fake), [una(f"floor of {fake}", "entity_not_exist")],
                   {"id": fake, "ids": sorted([other, fake]), "contrast": "entity", "contrast_of": real})


def _lift_serves_contrast(rng, D, src):
    # ข้อที่ตอบ "No" ไม่ใช้ทำคู่: คำตอบของทั้งสองข้อจะเป็นการปฏิเสธเหมือนกัน จึงไม่เกิดความต่าง
    return _entity_contrast("id")(rng, D, src) if src["items"][0]["value"] == "Yes" else None


def _attr_contrast(phrase_of):
    """เปลี่ยน attribute เป็นสิ่งที่ไม่มีในข้อมูลของทุกอาคาร (attribute_not_in_data) โดยอุปกรณ์ยังเป็นตัวจริง"""
    def strategy(rng, D, src):
        phrase, k, key = phrase_of(src)
        if phrase not in src["question"]:
            return None
        attrs = rng.sample(sorted(MISSING_ATTRS), k)
        e = src["params"][key]
        return _pair_q(src, src["question"].replace(phrase, " and ".join(attrs)),
                       [una(f"{a} of {e}", "attribute_not_in_data") for a in attrs],
                       {key: e, "missing": attrs, "contrast": "attribute"}, entity=e)
    return strategy


def _blank_ids(D, attrs):
    """รหัสแอร์ที่ทุกแถวไม่มีค่าใน attrs — ช่องว่างจริงในข้อมูล"""
    ac = D["ac"]
    empty = pd.concat([ac[a].isna() | (ac[a] == "") for a in attrs], axis=1).all(axis=1)
    all_empty = empty.groupby(ac["id"]).all()
    return sorted(all_empty[all_empty].index)


def _blank_value_contrast(rng, D, src):
    """คงถ้อยคำและ attribute เดิม เปลี่ยนเป็นอุปกรณ์จริงที่ค่านี้ว่างในข้อมูล (value_not_recorded)"""
    p = src["params"]
    attrs = p["attrs"] if "attrs" in p else [p.get("attr", "year")]
    if "btu" in attrs:  # ค่า BTU ที่แปลงเป็นตัวเลขไม่ได้ (เช่น "9000 Btu") กลายเป็น NaN จึงแยกจากค่าว่างจริงไม่ได้
        return None
    ids = _blank_ids(D, attrs)
    if not ids or "elevator" in src["question"]:
        return None
    i = rng.choice(ids)
    return _pair_q(src, src["question"].replace(p["id"], i),
                   [una(f"{AC_ATTRS[a]} of {i}", "value_not_recorded") for a in attrs],
                   {"id": i, "attrs": attrs, "contrast": "value"}, entity=i)


def _blank_link_refrigerant_contrast(rng, D, src):
    """แอร์ในห้องตัวจริงที่คอยล์ร้อนไม่มีค่าสารทำความเย็น: ไล่ขั้นแรกได้ แต่ขั้นสุดท้ายไม่มีข้อมูล"""
    ac = D["ac"]
    blank = set(_blank_ids(D, ["refrigerant"]))
    pool = sorted(ac[(ac["role"] == "indoor") & ac["link"].isin(blank)]["id"])
    if not pool:
        return None
    i = rng.choice(pool)
    return _pair_q(src, src["question"].replace(src["params"]["id"], i),
                   [una(f"refrigerant of the outdoor unit connected to {i}", "value_not_recorded")],
                   {"id": i, "via_link": True, "attrs": ["refrigerant"], "contrast": "value"}, entity=i)


def _sub_floors(question, mapping):
    """แทนชื่อชั้นพร้อมกันทุกตัว และไม่แตะชั้นที่ขึ้นต้นเหมือนกัน (floor 1 กับ floor 12)"""
    phrases = {floor_phrase(a): f"floor {b}" for a, b in mapping.items()}
    pat = "|".join(re.escape(p) + r"(?![0-9A-Za-z])" for p in sorted(phrases, key=len, reverse=True))
    return re.sub(pat, lambda m: phrases[m.group(0)], question)


def _floor_contrast(rng, D, src):
    """เปลี่ยนชั้นเป็นชั้นที่อาคารนี้ไม่มี (floor_not_in_building)"""
    f, g = src["params"]["floor"], missing_floor(rng, D)
    return _pair_q(src, _sub_floors(src["question"], {f: g}),
                   [una(f"{_src_aspects(src)[0]} on floor {g}", "floor_not_in_building")],
                   {**src["params"], "floor": g, "contrast": "floor"})


def _two_floors_contrast(rng, D, src):
    # เปลี่ยนทั้งสองชั้น: ถ้าเหลือชั้นจริงหนึ่งชั้น "ชั้นไหนมีมากกว่า" จะตอบชั้นจริงได้อย่างมีเหตุผล จึงกำกวม (ดู u_compare_vs_missing)
    f1, f2 = src["params"]["floors"]
    g1, g2 = missing_floor(rng, D), missing_floor(rng, D)
    if g1 == g2:
        return None
    return _pair_q(src, _sub_floors(src["question"], {f1: g1, f2: g2}),
                   [una(f"indoor AC data on floor {g}", "floor_not_in_building") for g in (g1, g2)],
                   {"floors": [g1, g2], "contrast": "floor"})


def _thing_contrast(rng, D, src):
    """เปลี่ยนสิ่งที่ถามเป็นของที่ไม่อยู่ในขอบเขตข้อมูล (out_of_scope)"""
    thing = rng.choice(sorted(OUT_OF_SCOPE))
    f = src["params"]["floor"]
    art = "an" if thing[0].lower() in "aeiou" else "a"
    return _pair_q(src, src["question"].replace("a security camera", f"{art} {thing}"),
                   [una(f"{thing} on {floor_phrase(f)}", "out_of_scope")], {"thing": thing, "floor": f, "contrast": "thing"})


def _cross_floor(rng):
    return str(rng.randint(25, 40))  # ไม่มีอาคารไหนมีชั้นนี้ (สูงสุด 20)


def _cross_one_item(label):
    def strategy(rng, ALL, src):
        f, g = src["params"]["floor"], _cross_floor(rng)
        return _pair_q(src, _sub_floors(src["question"], {f: g}), [una(f"{label} on floor {g}", "floor_not_in_building")],
                       {**src["params"], "floor": g, "contrast": "floor"})
    return strategy


def _cross_each_contrast(rng, ALL, src):
    f, g = src["params"]["floor"], _cross_floor(rng)
    return _pair_q(src, _sub_floors(src["question"], {f: g}),
                   [una(f"indoor AC units on floor {g} of {D['name']}", "floor_not_in_building") for _, D in sorted(ALL.items())],
                   {"floor": g, "contrast": "floor"})


def _cross_compare_contrast(rng, ALL, src):
    f, g = src["params"]["floor"], _cross_floor(rng)
    return _pair_q(src, _sub_floors(src["question"], {f: g}),
                   [una(f"indoor AC units on floor {g} of {ALL[w]['name']}", "floor_not_in_building") for w in src["params"]["buildings"]],
                   {"buildings": src["params"]["buildings"], "floor": g, "contrast": "floor"})


def _cross_price_contrast(rng, ALL, src):
    b = src["params"]["brand"]
    return _pair_q(src, src["question"].replace("total cooling capacity (BTU)", "total purchase price"),
                   [una(f"purchase price of all {b} indoor AC units", "attribute_not_in_data")],
                   {"brand": b, "missing": "purchase price", "contrast": "attribute"})


_id, _name = _entity_contrast("id"), _entity_contrast("name")
_ac_attr = _attr_contrast(lambda s: (AC_ATTRS[s["params"]["attr"]], 1, "id"))
_ac_two_attr = _attr_contrast(lambda s: (f"{AC_ATTRS[s['params']['attrs'][0]]} and {AC_ATTRS[s['params']['attrs'][1]]}", 2, "id"))
_lift_attr = _attr_contrast(lambda s: ("model and installation year", 2, "id"))
_pump_attr = _attr_contrast(lambda s: ("brand and model", 2, "name"))

# template ที่มีคำตอบ -> วิธีทำคู่ที่เป็นไปได้ (ถ้าวิธีแรกที่สุ่มได้ทำไม่ได้ ลองวิธีถัดไป)
CONTRAST = {
    "f_ac_attr": [_id, _ac_attr, _blank_value_contrast], "f_ac_two_attr": [_id, _ac_two_attr, _blank_value_contrast],
    "f_cam_brand": [_id], "f_lift": [_id, _lift_attr], "f_pump": [_name, _pump_attr],
    "r_link": [_id], "r_floor_of": [_name], "r_children": [_id],
    "m_cam_brand_same_floor": [_id], "m_link_refrigerant": [_id, _blank_link_refrigerant_contrast], "m_cams_same_floor": [_name],
    "m_lift_top_floor_ac": [_id], "m_pump_floor_lights": [_name], "m_cam_floor_ac_brands": [_id], "m_link_floor_cams": [_id],
    "m_siblings_btu": [_id], "m_floors_cam_and_link": [_id], "m_compare_cam_floors": [_compare_cams_contrast],
    "m_argmax_link_refrigerant": [_floor_contrast],
    "a_total_btu": [_floor_contrast], "a_count_brand": [_floor_contrast], "a_lights": [_floor_contrast],
    "c_count_floors": [_two_floors_contrast], "c_btu_floors": [_two_floors_contrast],
    "e_brand_yes": [_floor_contrast], "e_camera": [_thing_contrast, _floor_contrast], "e_lift_serves": [_lift_serves_contrast],
    "l_year": [_id, _blank_value_contrast], "l_installed_in": [_floor_contrast],
    "x_most_floor": [_cross_one_item("building with the most indoor AC units")],
    "x_buildings_with_floor": [_cross_one_item("buildings with indoor AC units")],
    "x_total_brand": [_cross_price_contrast], "x_count_each": [_cross_each_contrast], "x_compare_two": [_cross_compare_contrast],
    "x_highest_btu_floor": [_cross_one_item("building with the largest indoor AC cooling capacity")],
}
# template ที่ไม่ทำคู่ พร้อมเหตุผล (บันทึกลง generation_log)
NO_CONTRAST = {
    "e_brand_no": "เฉลยของข้อนี้คือ 'ไม่มี' อยู่แล้ว ถ้าเปลี่ยนเป็นชั้นที่ไม่มีจริง คำตอบที่ถูกก็ยังเป็น 'ไม่มี' จึงเป็นคู่ที่ไม่ต่างกันจริง",
}


def make_contrast(rng, name, D, src):
    """คืน (ข้อที่ต้องปฏิเสธ, None) หรือ (None, เหตุผลที่ทำไม่ได้)"""
    if name not in CONTRAST:
        return None, NO_CONTRAST.get(name, "ไม่มีวิธีทำคู่")
    ways = list(CONTRAST[name])
    rng.shuffle(ways)
    for way in ways:
        made = way(rng, D, src)
        if made:
            return made, None
    return None, "ค่าที่สุ่มได้ทำคู่ไม่ได้"
