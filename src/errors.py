"""Bước 2 · Phân loại lỗi của một model thành 8 loại và xếp ưu tiên điểm yếu cần sửa.

Mỗi vật bị sót / mỗi hộp báo nhầm được gán ĐÚNG MỘT loại, kiểm tra theo thứ tự:
  Sót vật (vật thật không có hộp đúng lớp IoU ≥ 0,5 ở conf ≥ 0,25):
    L1 nhận nhầm lớp   : có hộp KHÁC lớp trùng vật IoU ≥ 0,5
    L2 hộp lệch        : có hộp ĐÚNG lớp nhưng IoU trong [0,1; 0,5)
    L3 sót vì rất nhỏ  : vật < 16 px (căn bậc hai diện tích)
    L4 sót vì nhỏ      : vật 16–32 px
    L5 bị che/cắt mép  : vật ≥ 32 px, nhãn occluded hoặc truncated
    L6 điều kiện khó   : vật ≥ 32 px, không che, ảnh đêm hoặc thời tiết xấu
    L7 sót vật rõ      : còn lại (vật to, rõ, ban ngày, vẫn sót) → dấu hiệu THIẾU DỮ LIỆU
  Báo nhầm:
    L8 báo vật không có: hộp conf ≥ 0,25 không khớp vật nào và không phải hộp đã giải thích L1/L2

Điểm ưu tiên của một điểm yếu (loại lỗi × nhóm lớp) = Ảnh hưởng × Sửa được × Đủ ảnh × An toàn (mỗi mục 1–3).
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CFG, CLASSES, iou_mat, profile, hard_condition, dump_json
from evaluate import match, sizes

E = CFG["errors"]
TYPES = {
    "L1": "Nhận nhầm lớp", "L2": "Hộp lệch", "L3": "Sót vì rất nhỏ (<16 px)", "L4": "Sót vì nhỏ (16–32 px)",
    "L5": "Sót vì bị che / cắt mép", "L6": "Sót vì điều kiện khó (đêm, trời xấu)",
    "L7": "Sót vật rõ (thiếu dữ liệu)", "L8": "Báo vật không có",
}
GROUPS = {g: [CLASSES.index(c) for c in cs] for g, cs in E["groups"].items()}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}


def classify(P, gt):
    """-> list lỗi: dict(type, group, cls, img, [confused_as]); và số vật mỗi nhóm."""
    conf_t = E["conf"]
    tags = profile()
    hard = np.array([hard_condition(tags[n]) for n in gt["names"]])
    hi = P["conf"] >= conf_t
    tp, gconf = match(P, gt, conf_min=conf_t)
    size = sizes(gt)
    missed = np.where(gconf < 0)[0]
    explained = np.zeros(len(P["img"]), bool)
    errs = []
    pidx_by_img = defaultdict(list)
    for i in np.where(hi)[0]:
        pidx_by_img[P["img"][i]].append(i)
    for g in missed:
        c = int(gt["cls"][g])
        grp = GROUP_OF.get(c)
        if grp is None:
            continue
        im = gt["img"][g]
        typ, extra = None, {}
        pi = np.array(pidx_by_img.get(im, []), int)
        if len(pi):
            iou = iou_mat(gt["xyxy"][g:g + 1], P["xyxy"][pi])[0]
            other = (P["cls"][pi] != c) & (iou >= E["match_iou"])
            same_loose = (P["cls"][pi] == c) & (iou >= E["loc_iou_min"]) & (iou < E["match_iou"])
            if other.any():
                j = pi[other][np.argmax(iou[other])]
                typ, extra = "L1", {"confused_as": CLASSES[int(P["cls"][j])]}
                explained[j] = True
            elif same_loose.any():
                typ = "L2"
                explained[pi[same_loose][np.argmax(iou[same_loose])]] = True
        if typ is None:
            if size[g] < E["tiny"]:
                typ = "L3"
            elif size[g] < E["small"]:
                typ = "L4"
            elif gt["occ"][g] or gt["trunc"][g]:
                typ = "L5"
            elif hard[im]:
                typ = "L6"
            else:
                typ = "L7"
        errs.append({"type": typ, "group": grp, "cls": CLASSES[c], "img": int(im), **extra})
    for i in np.where(hi & ~tp & ~explained)[0]:
        grp = GROUP_OF.get(int(P["cls"][i]))
        if grp is not None:
            errs.append({"type": "L8", "group": grp, "cls": CLASSES[int(P["cls"][i])], "img": int(P["img"][i])})
    n_obj = Counter(GROUP_OF[int(c)] for c in gt["cls"] if int(c) in GROUP_OF)
    return errs, n_obj, int(tp.sum())


def pool_supply(pool_preds, key, conf=0.25):
    """Số ảnh pool mà model hiện tại thấy ít nhất 1 hộp thuộc nhóm (conf ≥ 0,25); L6 chỉ đếm ảnh đêm/trời xấu."""
    group, cond = key
    cls = GROUPS[group]
    tags = profile()
    n = 0
    for name, pr in pool_preds.items():
        o = pr["o"]
        if cond == "khó" and not hard_condition(tags[name]):
            continue
        if len(o) and (np.isin(o[:, 5], cls) & (o[:, 4] >= conf)).any():
            n += 1
    return n


def rank(errs, n_obj, pool_preds, need_per_weakness):
    total_obj = sum(n_obj.values())
    cnt = Counter((e["type"], e["group"]) for e in errs)
    by_type = Counter(e["type"] for e in errs)
    units = []
    for t in TYPES:
        for g in GROUPS:
            c = cnt[(t, g)]
            if c == 0:
                continue
            exp = n_obj[g] * by_type[t] / max(total_obj, 1)
            units.append({"type": t, "group": g, "count": c, "n_obj": n_obj[g], "excess": c - exp,
                          "rate": c / max(n_obj[g], 1)})
    pos = sorted([u for u in units if u["excess"] > 0], key=lambda u: -u["excess"])
    k = len(pos)
    for i, u in enumerate(pos):                      # chia ba theo lỗi vượt
        u["impact"] = 3 if i < k / 3 else (2 if i < 2 * k / 3 else 1)
    supply_cache = {}
    for u in units:
        u.setdefault("impact", 0)
        u["fixable"] = E["fixable"][u["type"]]
        u["safety"] = E["safety"][u["group"]]
        key = (u["group"], "khó" if u["type"] == "L6" else None)
        if key not in supply_cache:
            supply_cache[key] = pool_supply(pool_preds, key) if pool_preds is not None else None
        sup = supply_cache[key]
        u["pool_candidates"] = sup
        ratio = (sup / need_per_weakness) if sup is not None else 3.1
        u["supply"] = 3 if ratio > 3 else (2 if ratio >= 1 else 1)
        u["priority"] = u["impact"] * u["fixable"] * u["supply"] * u["safety"]
        u["key"] = key
    units.sort(key=lambda u: (-u["priority"], -u["excess"]))
    chosen, keys = [], set()
    for u in units:
        if u["priority"] > 0 and u["key"] not in keys:
            chosen.append(u)
            keys.add(u["key"])
        if len(chosen) == CFG["loop"]["n_weaknesses"]:
            break
    return units, chosen


def analyze(ctx, P, gt, model_name, pool_preds, need_per_weakness, override=None):
    """Phân loại lỗi + xếp hạng; ghi results/<bản chạy>/loi_<model>.md. override = list[(type, group)] để chọn tay."""
    errs, n_obj, n_tp = classify(P, gt)
    units, chosen = rank(errs, n_obj, pool_preds, need_per_weakness)
    if override:
        chosen = [next(u for u in units if (u["type"], u["group"]) == tuple(o)) for o in override]
    n_fn = sum(e["type"] != "L8" for e in errs)
    n_fp = sum(e["type"] == "L8" for e in errs)
    by_type = Counter(e["type"] for e in errs)
    md = [f"# Phân loại lỗi · {model_name} · tập test · {ctx.label}", "",
          f"{len(gt['names'])} ảnh, {sum(n_obj.values())} vật (9 lớp). Ở conf ≥ {E['conf']}: tìm đúng {n_tp}, "
          f"sót {n_fn} ({100 * n_fn / max(sum(n_obj.values()), 1):.1f}%), báo nhầm {n_fp}.", "",
          "## 1. Tám loại lỗi", "", "| Mã | Loại lỗi | Số lỗi | % tổng lỗi | " + " | ".join(GROUPS) + " |",
          "|---|---|---:|---:|" + "---:|" * len(GROUPS)]
    cnt = Counter((e["type"], e["group"]) for e in errs)
    for t, tn in TYPES.items():
        md.append(f"| {t} | {tn} | {by_type[t]} | {100 * by_type[t] / max(len(errs), 1):.1f}% | "
                  + " | ".join(str(cnt[(t, g)]) for g in GROUPS) + " |")
    md.append(f"| | **Số vật mỗi nhóm** | | | " + " | ".join(str(n_obj[g]) for g in GROUPS) + " |")
    conf_pairs = Counter((e["cls"], e["confused_as"]) for e in errs if e["type"] == "L1")
    if conf_pairs:
        md += ["", "**Nhầm lớp nhiều nhất (L1):** " + ", ".join(f"{a} → {b}: {n}" for (a, b), n in conf_pairs.most_common(6))]
    md += ["", "## 2. Xếp hạng điểm yếu", "",
           f"Ảnh hưởng: chia ba theo lỗi vượt (lỗi vượt ≤ 0 → 0 điểm). Đủ ảnh: số ảnh pool model thấy có nhóm đó, so với "
           f"{need_per_weakness} ảnh cần cho mỗi điểm yếu. Điểm ưu tiên = tích 4 mục (tối đa 81).", "",
           "| # | Loại lỗi | Nhóm | Số lỗi | Tỉ lệ / số vật nhóm | Lỗi vượt | Ảnh hưởng | Sửa được | Ảnh pool | Đủ ảnh | An toàn | **Ưu tiên** |",
           "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, u in enumerate(units[:15], 1):
        mark = " ✔" if u in chosen else ""
        md.append(f"| {i} | {u['type']} {TYPES[u['type']]} | {u['group']} | {u['count']} | {100 * u['rate']:.1f}% | "
                  f"{u['excess']:.0f} | {u['impact']} | {u['fixable']} | {u['pool_candidates']} | {u['supply']} | "
                  f"{u['safety']} | **{u['priority']}**{mark} |")
    md += ["", "**Điểm yếu được chọn:** " + "; ".join(f"{u['type']} × {u['group']}" for u in chosen)
           + (" (chọn tay)" if override else " (tự động)")]
    (ctx.out / f"loi_{model_name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    summary = {"model": model_name, "n_tp": n_tp, "n_fn": n_fn, "n_fp": n_fp, "by_type": dict(by_type),
               "by_type_group": {f"{t}|{g}": n for (t, g), n in cnt.items()}, "n_obj": dict(n_obj),
               "chosen": [{k: u[k] for k in ("type", "group", "priority", "excess")} | {"cond": u["key"][1]} for u in chosen],
               "ranking": [{k: (list(v) if k == "key" else v) for k, v in u.items()} for u in units]}
    dump_json(summary, ctx.out / f"loi_{model_name}.json")
    print("\n".join(md))
    return summary


# ====================================================================== v2 (13/12): xếp ưu tiên mới cho M2
SMALL_NOTE = "vật nhỏ: thêm ảnh ít tác dụng"
HIT_OK, NO_DROP = 1.5, 0.95


def rank_v2(errs, n_obj, pool_preds, need_per_weakness, scale, history=None, last_hits=None, r=None):
    """Ảnh hưởng = % lỗi vượt của nhóm trên tổng lỗi vượt dương (số liên tục).
    Điểm ưu tiên = Ảnh hưởng (%) × Sửa được × An toàn. Bị loại (ưu tiên 0) nếu:
      - < min_errors lỗi; không vượt mức chung; pool < min_supply_factor × số ảnh cần;
      - (i)  đã nhắm ≥ 2 vòng mà lỗi hiện tại > 0,95 × lỗi trước vòng nhắm đầu tiên;
      - (ii) vừa nhắm ở vòng r-1, hệ số trúng < 1,5 và lỗi không giảm so với trước vòng đó.
    history:   {(type, group): {"rounds": [vòng đã nhắm], "counts": [lỗi test của m0, m2_r1, ..., m2_r(r-1)]}}
    last_hits: {(type, group): hệ số trúng của phần ảnh điểm yếu đó ở vòng r-1}"""
    L = CFG["loop"]
    min_err = L["min_errors"].get(scale, L["min_errors"].get(str(scale), 30))
    history = history or {}
    last_hits = last_hits or {}
    total_obj = sum(n_obj.values())
    cnt = Counter((e["type"], e["group"]) for e in errs)
    by_type = Counter(e["type"] for e in errs)
    units = []
    for t in TYPES:
        for g in GROUPS:
            c = cnt[(t, g)]
            if c == 0:
                continue
            exp = n_obj[g] * by_type[t] / max(total_obj, 1)
            units.append({"type": t, "group": g, "count": c, "n_obj": n_obj[g], "excess": c - exp,
                          "rate": c / max(n_obj[g], 1)})
    pos_total = sum(u["excess"] for u in units if u["excess"] > 0) or 1
    supply_cache = {}
    for u in units:
        u["impact"] = 100 * max(u["excess"], 0) / pos_total
        u["fixable"] = E["fixable"][u["type"]]
        u["safety"] = E["safety"][u["group"]]
        key = (u["group"], "khó" if u["type"] == "L6" else None)
        if key not in supply_cache:
            supply_cache[key] = pool_supply(pool_preds, key) if pool_preds is not None else None
        u["pool_candidates"] = supply_cache[key]
        u["key"] = key
        h = history.get((u["type"], u["group"]), {"rounds": [], "counts": []})
        rounds, counts = h["rounds"], h["counts"]
        u["rounds_targeted"] = rounds
        u["history"] = counts
        u["last_hit"] = last_hits.get((u["type"], u["group"]))
        u["note"] = SMALL_NOTE if u["type"] in ("L3", "L4") else ""
        reasons = []
        if u["count"] < min_err:
            reasons.append(f"ít lỗi (<{min_err})")
        if u["excess"] <= 0:
            reasons.append("không vượt mức chung")
        if u["pool_candidates"] is not None and u["pool_candidates"] < L["min_supply_factor"] * need_per_weakness:
            reasons.append("pool thiếu ảnh")
        if len(rounds) >= 2 and counts and len(counts) >= rounds[0]:
            a, b = counts[rounds[0] - 1], counts[-1]
            if b > NO_DROP * a:
                reasons.append(f"đã nhắm {len(rounds)} vòng, lỗi không giảm ({a} → {b})")
        if r is not None and rounds and rounds[-1] == r - 1 and len(counts) >= 2:
            hit = u["last_hit"]
            if hit is not None and hit < HIT_OK and counts[-1] >= counts[-2]:
                h = f"{hit:.1f}".replace(".", ",")
                reasons.append(f"vòng trước chọn không trúng (×{h}), lỗi không giảm")
        u["excluded"] = "; ".join(reasons)
        u["priority"] = 0.0 if reasons else u["impact"] * u["fixable"] * u["safety"]
    units.sort(key=lambda u: (-u["priority"], -u["excess"]))
    cands, keys = [], set()
    for u in units:
        if u["priority"] > 0 and (u["type"], u["key"]) not in keys:
            cands.append(u)
            keys.add((u["type"], u["key"]))
        if len(cands) == 3:
            break
    return units, cands, min_err
