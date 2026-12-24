"""Bước 4 · Đánh giá cuối trên val (niêm phong) + bảng phụ val_full, và tổng hợp số liệu cho báo cáo.

  final(ctx)   -> results/<bản chạy>/KET_QUA.md
"""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CFG, RUNS, Ctx, pct, read_list
import evaluate as EV
import errors as ER
import loop as LP


def v1_ctx(ctx):
    """Bản đầu (v1) cùng quy mô, để so sánh; None nếu chưa từng chạy."""
    d = RUNS / f"{ctx.m0_runs.name}-v1"
    return Ctx(ctx.scale, "") if ctx.variant and d.exists() else None


def models(ctx, rounds=None):
    rounds = rounds or CFG["loop"]["rounds"]
    out = [("m0", ctx.m0())]
    for r in range(1, rounds + 1):
        for b in ("m1", "m2"):
            out.append((f"{b}_r{r}", ctx.weights(b, r)))
    out = [(n, w) for n, w in out if Path(w).exists()]
    v1 = v1_ctx(ctx)
    if v1:                                # thêm model cuối của bản đầu để so sánh
        for b in ("m1", "m2"):
            w = v1.weights(b, rounds)
            if Path(w).exists():
                out.append((f"v1_{b}_r{rounds}", w))
    return out


def import_v1_preds(ctx, sets, rounds):
    import shutil
    v1 = v1_ctx(ctx)
    if v1 is None:
        return
    for s in sets:
        for b in ("m1", "m2"):
            src = EV.pred_file(v1, f"{b}_r{rounds}", s)
            dst = EV.pred_file(ctx, f"v1_{b}_r{rounds}", s)
            if src.exists() and not dst.exists():
                shutil.copyfile(src, dst)


def cell(res, unit, nm, metric, ref=True):
    r = res.get((unit, nm, metric))
    if r is None or np.isnan(r["value"]):
        return "–"
    s = f"{pct(r['value'])}"
    if ref and "diff" in r:
        sig = "*" if r["dlo"] > 0 or r["dhi"] < 0 else ""
        s += f" ({100 * r['diff']:+.1f}{sig})"
    return s


def diff_ci(res, unit, a, b, metric, ref_name):
    """Chênh a − b dùng kết quả so với ref chung (xấp xỉ: hiệu điểm, không có KTC ghép riêng)."""
    ra, rb = res.get((unit, a, metric)), res.get((unit, b, metric))
    if not ra or not rb:
        return None
    return ra["value"] - rb["value"]


def final(ctx, sets=None, boot=None):
    sets = sets or (["val", "val_full"] if ctx.scale >= 10 else ["val"])
    if ctx.variant:
        import_v1_preds(ctx, sets, CFG["loop"]["rounds"])
    ms = models(ctx)
    names = [n for n, _ in ms]
    md = [f"# Kết quả · {ctx.label}", ""]
    rmax = max(int(n.split("_r")[1]) for n in names if "_r" in n and not n.startswith("v1_")) if len(names) > 1 else 0
    # ---- thành phần ảnh chọn mỗi vòng
    md += ["## 1. Ảnh mới chọn mỗi vòng (đếm sau khi mở nhãn)", "",
           "| Vòng | Nhánh | Điểm yếu (cách chọn) | Hệ số trúng | Ảnh mới | Vật | Lớp yếu | Truck+bus | Pedestrian | Ảnh đêm | Ảnh đông | Ảnh fine-tune |",
           "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in range(1, rmax + 1):
        for b in ("m2", "m1"):
            f = ctx.out / "vong" / b / f"r{r}" / "selection.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text(encoding="utf-8"))
            st = j["stats"]
            nft = len(read_list(ctx.list_file(f"{b}_r{r}_ft")))
            hs = []
            for row in j.get("hit", []):
                for u in j["weaknesses"]:
                    k = f"{u['type']}×{u['group']}"
                    if row["phần"].endswith(k) and row.get(k, {}).get("hệ số"):
                        hs.append(f"×{row[k]['hệ số']:.1f}")
            md.append(f"| {r} | {b.upper()} | {'; '.join(u['type'] + '×' + u['group'] for u in j['weaknesses'])} ({j.get('how', 'tự động')}) | "
                      f"{', '.join(hs) or '–'} | {sum(j['composition'].values())} | {st.get('vật', 0)} | {st['lớp yếu']} | {st['truck+bus']} | "
                      f"{st.get('pedestrian', 0)} | {st['ảnh đêm']} | {st['ảnh đông']} | {nft} |")
    # ---- chấm
    allres = {}
    for s in sets:
        for n, w in ms:
            EV.predict(ctx, w, n, s)
        res = EV.report(ctx, s, names, ref="m0", boot=boot, tag="cuoi")
        allres[s] = res
        md += ["", f"## 2. Chấm trên {s} ({len(ctx.names(s))} ảnh) · (±x*) = chênh so với M0, * = có ý nghĩa", "",
               "| Chỉ số | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        rows = [("mAP50 tổng (9 lớp)", "Tổng thể", "mAP50"), ("mAP50 lớp yếu", "mAP50 lớp yếu", "mAP50"),
                ("mAP50 truck+bus", "mAP50 truck+bus", "mAP50"), ("Recall@0,25 tổng", "Tổng thể", "recall"),
                ("Precision@0,25 tổng", "Tổng thể", "precision"),
                ("Recall vật lớp yếu", "Vật lớp yếu (rider/xe máy/xe đạp)", "recall"),
                ("Recall vật truck/bus", "Vật truck/bus", "recall"), ("Recall vật nhỏ <32", "Vật nhỏ (<32 px)", "recall"),
                ("mAP50 ảnh đêm", "Đêm", "mAP50")]
        rows += [(f"Nhóm {g}: mAP50", f"Nhóm {g}: mAP50", "mAP50") for g in ER.GROUPS]
        rows += [(f"Nhóm {g}: recall vật", f"Nhóm {g}: vật", "recall") for g in ER.GROUPS]
        rows += [(f"AP50 {c}", f"Lớp: {c}", "mAP50") for c in
                 ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign")]
        for lab, unit, metric in rows:
            md.append(f"| {lab} | " + " | ".join(cell(res, unit, n, metric) for n in names) + " |")
        # ---- 8 loại lỗi trên tập này
        md += ["", f"### Tám loại lỗi trên {s} (conf ≥ 0,25)", "",
               "| Loại lỗi | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        gt = ctx.gt(s)
        cnts = {}
        for n, _ in ms:
            errs, n_obj, n_tp = ER.classify(EV.load_pkl(EV.pred_file(ctx, n, s)), gt)
            cnts[n] = (Counter(e["type"] for e in errs), n_tp)
        for t, tn in ER.TYPES.items():
            md.append(f"| {t} {tn} | " + " | ".join(str(cnts[n][0][t]) for n in names) + " |")
        md.append("| Tìm đúng (TP) | " + " | ".join(str(cnts[n][1]) for n in names) + " |")
    # ---- ngưỡng thành công (trên val), đo trên nhóm được M2 nhắm nhiều nhất
    res = allres["val"]
    last = f"_r{rmax}"
    m1, m2 = "m1" + last, "m2" + last
    if m1 in names and m2 in names:
        cnt = Counter()
        for r in range(1, rmax + 1):
            f = ctx.out / "vong" / "m2" / f"r{r}" / "selection.json"
            if f.exists():
                for u in json.loads(f.read_text(encoding="utf-8"))["weaknesses"]:
                    cnt[u["group"]] += 1
        g = cnt.most_common(1)[0][0] if cnt else "lớp yếu"
        ur, ua = f"Nhóm {g}: vật", f"Nhóm {g}: mAP50"
        v = lambda u, n, k: res.get((u, n, k), {}).get("value", float("nan"))
        c1 = res[("Tổng thể", m2, "mAP50")]
        md += ["", f"## 3. Đối chiếu ngưỡng thành công (val) · nhóm được M2 nhắm nhiều nhất: **{g}** ({cnt[g]} lượt)", "",
               "| # | Ngưỡng | Kết quả | Đạt? |", "|---|---|---|---|"]
        md.append(f"| 1 | M2 cuối > M0 (mAP50 tổng, KTC không chứa 0) | {100 * c1['diff']:+.1f} "
                  f"[{100 * c1['dlo']:+.1f}; {100 * c1['dhi']:+.1f}] | {'Đạt' if c1['dlo'] > 0 else 'Chưa đạt'} |")
        d2 = v(ur, m2, "recall") - v(ur, "m0", "recall")
        a2 = v(ua, m2, "mAP50") - v(ua, "m0", "mAP50")
        md.append(f"| 2 | Nhóm {g}: recall M2 − M0 ≥ +3 | recall {100 * d2:+.1f} · AP {100 * a2:+.1f} | {'Đạt' if d2 >= 0.03 else 'Chưa đạt'} |")
        d3 = v("Tổng thể", m2, "mAP50") - v("Tổng thể", m1, "mAP50")
        md.append(f"| 3 | M2 hơn M1 về mAP50 tổng | {100 * d3:+.1f} | {'Đạt' if d3 > 0 else 'Chưa đạt'} |")
        d4 = v(ur, m2, "recall") - v(ur, m1, "recall")
        md.append(f"| 4 | Nhóm {g}: recall M2 không kém M1 quá 1 điểm | {100 * d4:+.1f} | {'Đạt' if d4 >= -0.01 else 'Chưa đạt'} |")
        wl = v("Vật lớp yếu (rider/xe máy/xe đạp)", m2, "recall") - v("Vật lớp yếu (rider/xe máy/xe đạp)", "m0", "recall")
        md += ["", f"Tham khảo (so với đợt trước): recall lớp yếu M2 − M0 = {100 * wl:+.1f}. "
               "Ở bản chạy thử, số liệu chỉ để kiểm tra pipeline, không dùng để kết luận."]
    f = ctx.out / "KET_QUA.md"
    f.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return f
