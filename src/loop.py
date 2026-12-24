"""Bước 2–3 · Train M0 và vòng lặp active learning cho M2 (60% cũ + 40% mới) và M1 (chỉ ảnh mới).

Mỗi vòng r, mỗi nhánh:
  (1) model vòng trước dự đoán test → phân loại lỗi → chọn 2 điểm yếu (tự động theo điểm ưu tiên, ghi đè được)
  (2) model vòng trước dự đoán pool còn lại (ảnh gốc + ảnh lật) → chọn B ảnh mới theo công thức đợt trước:
      60% điểm yếu / 30% bất định / 10% ngẫu nhiên, lọc đa dạng k-center, mỗi tầng ≤ 40%. KHÔNG đọc nhãn pool.
  (3) mở nhãn B ảnh đó
  (4) tập fine-tune: M2 = B mới + 1,5B cũ (bốc theo tầng từ train + ảnh đã chọn các vòng trước); M1 = B mới
  (5) train tiếp từ model vòng trước, 12 epoch, chọn checkpoint trên test
Chạy lại cùng lệnh: phần nào xong rồi thì bỏ qua.
"""
import csv, hashlib, json, random, shutil, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (pct, CFG, CLASSES, DS, W, Ctx, read_list, write_list, rel_of, name_of, abs_path, save_pkl, load_pkl,
                    load_gt, subset_gt,
                    iou_mat, profile, tod_group, wx_group, dens_group, hard_condition, yaml_data, dump_json)
import evaluate as EV
import errors as ER

L = CFG["loop"]
M = CFG["model"]


def fmt_t(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class Progress:
    """Ghi TIEN_DO.md sau mỗi epoch."""

    def __init__(self, title):
        self.title, self.t0, self.t_last, self.times = title, time.time(), time.time(), []

    def __call__(self, tr):
        now = time.time()
        self.times.append(now - self.t_last)
        self.t_last = now
        ep, total = tr.epoch + 1, tr.epochs
        per = sum(self.times[-5:]) / len(self.times[-5:])
        m = tr.metrics or {}
        (Path(tr.save_dir) / "TIEN_DO.md").write_text(
            f"# {self.title}\n\n- {time.strftime('%H:%M:%S %d/%m')} · epoch **{ep}/{total}** · {fmt_t(per)}/epoch · "
            f"còn ≈ {fmt_t(per * (total - ep))}\n- test mAP50 {m.get('metrics/mAP50(B)', 0):.4f} · "
            f"mAP50-95 {m.get('metrics/mAP50-95(B)', 0):.4f}\n", encoding="utf-8")


def best_row(run):
    rows = [{k.strip(): v for k, v in x.items()} for x in csv.DictReader(open(run / "results.csv", encoding="utf-8"))]
    b = max(rows, key=lambda x: 0.1 * float(x["metrics/mAP50(B)"]) + 0.9 * float(x["metrics/mAP50-95(B)"]))
    return len(rows), int(float(b["epoch"])), float(b["metrics/mAP50(B)"]), float(b["metrics/mAP50-95(B)"])


# ------------------------------------------------------------------ M0
def train_m0(ctx, workers=None):
    run = ctx.m0_runs / "m0"
    if (run / "DONE").exists():
        print("M0 đã có:", ctx.m0())
        return ctx.m0()
    from ultralytics import YOLO
    data = yaml_data(DS / f"x{ctx.scale}_data_m0.yaml", ctx.list_file("train"), ctx.list_file("test"))
    resume = (run / "weights" / "last.pt").exists()
    model = YOLO(str(run / "weights" / "last.pt") if resume else M["weights"])
    model.add_callback("on_fit_epoch_end", Progress(f"Train M0 · {ctx.label}"))
    t0 = time.time()
    if resume:
        model.train(resume=True)
    else:
        c = CFG["m0"]
        model.train(data=str(data), project=str(ctx.m0_runs), name="m0", exist_ok=True, imgsz=M["imgsz"],
                    batch=M["batch"], epochs=c["epochs"], patience=c["patience"], optimizer=M["optimizer"],
                    lr0=c["lr0"], warmup_epochs=c["warmup_epochs"], cos_lr=c["cos_lr"], amp=M["amp"],
                    seed=CFG["seed"], deterministic=True, workers=workers or M["workers"], plots=True, verbose=False)
    n, be, m50, m5095 = best_row(run)
    (run / "DONE").write_text(json.dumps({"epochs": n, "best_epoch": be, "test_mAP50": m50, "test_mAP50_95": m5095,
                                          "minutes": (time.time() - t0) / 60}), encoding="utf-8")
    ctx.log(f"\n## M0 · {ctx.label}\n- {n} epoch, tốt nhất epoch {be}: test mAP50 {100 * m50:.1f}% · "
            f"mAP50-95 {100 * m5095:.1f}% ({(time.time() - t0) / 60:.0f} phút)")
    return ctx.m0()


# ------------------------------------------------------------------ dự đoán pool
def predict_pool(ctx, weights, lines, batch=16, chunk=64):
    """-> dict name -> {'o': (n,6) [x1,y1,x2,y2,conf,cls], 'f': hộp trên ảnh lật đã đổi về toạ độ gốc}."""
    key = hashlib.md5((str(weights) + "|" + "|".join(lines)).encode()).hexdigest()[:12]
    cache = ctx.out / "_cache" / f"pool_pred_{key}.pkl.gz"
    if cache.exists():
        return load_pkl(cache)
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out, t0 = {}, time.time()
    for s in range(0, len(lines), chunk):
        ls = lines[s:s + chunk]
        ims = [cv2.imread(abs_path(l)) for l in ls]
        fl = [np.ascontiguousarray(im[:, ::-1]) for im in ims]
        res = model.predict(ims + fl, imgsz=M["imgsz"], conf=L["predict_conf"], iou=0.7, max_det=300,
                            half=True, batch=batch, verbose=False)
        for k, l in enumerate(ls):
            o = res[k].boxes.data.cpu().numpy()[:, :6]
            f = res[k + len(ls)].boxes.data.cpu().numpy()[:, :6].copy()
            if len(f):
                x1 = W - f[:, 2]; x2 = W - f[:, 0]
                f[:, 0], f[:, 2] = x1, x2
            out[name_of(l)] = {"o": o.astype(np.float32), "f": f.astype(np.float32)}
        done = s + len(ls)
        print(f"\r  dự đoán pool {done}/{len(lines)} · {done / (time.time() - t0):.0f} ảnh/s", end="", flush=True)
    print()
    save_pkl(out, cache)
    return out


# ------------------------------------------------------------------ điểm ảnh (công thức đợt trước)
def uncertainty_score(pr, topk):
    o, f = pr["o"], pr["f"]
    if len(o) == 0:
        return 0.0
    p = np.clip(o[:, 4], 1e-6, 1 - 1e-6)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2)
    inc = np.ones(len(o))
    if len(f):
        iou = iou_mat(o[:, :4], f[:, :4])
        iou[o[:, 5][:, None] != f[:, 5][None, :]] = 0
        inc = 1 - iou.max(1)
    return float(np.sort(0.5 * (ent + inc))[::-1][:topk].mean())


def weakness_score(pr, cls, ok=True):
    """Tổng độ tự tin các hộp dự đoán thuộc nhóm lớp điểm yếu. L6: chỉ tính ảnh đêm / trời xấu."""
    o = pr["o"]
    if not ok or len(o) == 0:
        return 0.0
    return float(o[np.isin(o[:, 5], cls), 4].sum())


def weakness_score_v2(pr, u, hard_ok=True):
    """Điểm ảnh theo đúng loại lỗi (v2, chỉ dùng cho M2). Không đọc nhãn pool.
      L1 nhầm lớp : tổng min(conf) của các cặp hộp KHÁC lớp chồng nhau (IoU ≥ l1_pair_iou), ít nhất một hộp thuộc nhóm
      L2 hộp lệch : tổng conf hộp thuộc nhóm (mật độ, như v1; cách so ảnh lật chỉ trúng ×0,7 ở ×1)
      L5 bị che   : tổng conf hộp thuộc nhóm chồng lên hộp khác (IoU ≥ l5_overlap_iou)
      L6          : như L7 nhưng chỉ ảnh đêm / trời xấu
      còn lại     : tổng conf hộp thuộc nhóm (như đợt trước)"""
    cls = ER.GROUPS[u["group"]]
    t = u["type"]
    o = pr["o"]
    if len(o) == 0 or (t == "L6" and not hard_ok):
        return 0.0
    ing = np.isin(o[:, 5], cls)
    if not ing.any():
        return 0.0
    if t == "L1":
        iou = iou_mat(o[:, :4], o[:, :4])
        diff = o[:, 5][:, None] != o[:, 5][None, :]
        pair = (iou >= L["l1_pair_iou"]) & diff & (ing[:, None] | ing[None, :])
        i, j = np.where(np.triu(pair, 1))
        return float(np.minimum(o[i, 4], o[j, 4]).sum())
    if t == "L5":
        iou = iou_mat(o[:, :4], o[:, :4])
        np.fill_diagonal(iou, 0)
        m = ing & (iou.max(1) >= L["l5_overlap_iou"])
        return float(o[m, 4].sum())
    return float(o[ing, 4].sum())


def k_center(names, feats, k, strata, cap):
    X = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    chosen, cnt = [0], Counter([strata[0]])
    d = 1 - X @ X[0]
    while len(chosen) < min(k, len(names)):
        order = np.argsort(-d)
        pick = next((i for i in order if i not in chosen and cnt[strata[i]] < cap), None)
        if pick is None:
            pick = next(i for i in order if i not in chosen)
        chosen.append(pick); cnt[strata[pick]] += 1
        d = np.minimum(d, 1 - X @ X[pick])
    return [names[i] for i in chosen]


def embed(weights, paths, batch=32):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out = []
    for s in range(0, len(paths), batch):
        v = model.embed(paths[s:s + batch], imgsz=M["imgsz"], verbose=False)
        out += [x.cpu().numpy().ravel() for x in v]
    return np.stack(out)


def budget(ctx):
    return int(round(L["new_per_round_frac"] * ctx.size("pool")))


def need_per_weakness(ctx):
    return int(budget(ctx) * L["split_new"]["weakness"] / L["n_weaknesses"])


def select(ctx, weights, remain_lines, preds, weaknesses, seed, mode="v1"):
    """mode v1: điểm điểm-yếu = tổng conf nhóm (M1). mode v2: điểm theo loại lỗi (M2).
    -> (dòng ảnh đã chọn, thành phần, phần của từng ảnh)"""
    B = budget(ctx)
    rng = np.random.default_rng(seed)
    tags = profile()
    line_of = {name_of(l): l for l in remain_lines}
    names = list(line_of)
    n_hi = {n: int((preds[n]["o"][:, 4] >= 0.25).sum()) for n in names}   # mật độ ước từ dự đoán, không nhìn nhãn
    stratum = {n: (tod_group(tags[n]["timeofday"]), wx_group(tags[n]["weather"]), dens_group(n_hi[n])) for n in names}
    hard = {n: hard_condition(tags[n]) for n in names}
    sp = L["split_new"]
    n_w = int(B * sp["weakness"])
    kw = [n_w // len(weaknesses)] * len(weaknesses)
    kw[0] += n_w - sum(kw)
    parts = []
    for u, k in zip(weaknesses, kw):
        cls = ER.GROUPS[u["group"]]
        if mode == "v2":
            sc = {n: weakness_score_v2(preds[n], u, hard[n]) for n in names}
        else:
            cond = u.get("cond")
            sc = {n: weakness_score(preds[n], cls, ok=(cond != "khó" or hard[n])) for n in names}
        parts.append((f"điểm yếu {u['type']}×{u['group']}", k, sc))
    parts.append(("bất định", int(B * sp["uncertainty"]),
                  {n: uncertainty_score(preds[n], L["topk_box_mean"]) for n in names}))
    chosen, comp, part_of = [], {}, {}
    cap_share = L["max_share_per_stratum"]
    for part, k, scores in parts:
        taken = set(chosen)
        left = [n for n in names if n not in taken]
        cand = sorted(left, key=lambda n: -scores[n])[: L["candidate_factor"] * k]
        cand = [n for n in cand if scores[n] > 0] or cand
        if len(cand) > k:
            feats = embed(weights, [abs_path(line_of[n]) for n in cand])
            got = k_center(cand, feats, k, [stratum[n] for n in cand], cap=max(1, int(cap_share * k)))
        else:
            got = cand
        chosen += got
        comp[part] = len(got)
        part_of.update({n: part for n in got})
    taken = set(chosen)
    left = [n for n in names if n not in taken]
    k = B - len(chosen)
    rnd = list(rng.choice(left, k, replace=False))
    chosen += rnd
    comp["ngẫu nhiên"] = k
    part_of.update({n: "ngẫu nhiên" for n in rnd})
    return [line_of[n] for n in chosen], comp, part_of


def errs_per_image(errs, n_img):
    """-> dict (type, group) -> mảng số lỗi theo ảnh; và tổng lỗi theo ảnh."""
    from collections import defaultdict
    d = defaultdict(lambda: np.zeros(n_img))
    tot = np.zeros(n_img)
    for e in errs:
        d[(e["type"], e["group"])][e["img"]] += 1
        tot[e["img"]] += 1
    return d, tot


def hit_rate(ctx, preds, sel_lines, part_of, weaknesses, test_P, test_gt):
    """Độ trúng của ảnh vừa chọn (sau khi MỞ nhãn): số lỗi của model vòng trước thuộc đúng điểm yếu / ảnh
    trong từng phần, chia cho cùng con số trên test (cùng phân bố, đã có nhãn). Không dùng nhãn ảnh pool chưa chọn."""
    names = [name_of(l) for l in sel_lines]
    gt = subset_gt(load_gt("pool"), names)
    P = {"img": [], "cls": [], "conf": [], "xyxy": []}
    for i, n in enumerate(names):
        o = preds[n]["o"]
        P["img"].append(np.full(len(o), i, np.int32)); P["cls"].append(o[:, 5].astype(np.int16))
        P["conf"].append(o[:, 4].astype(np.float32)); P["xyxy"].append(o[:, :4].astype(np.float32))
    P = {k: np.concatenate(v) for k, v in P.items()}
    e_sel, _, _ = ER.classify(P, gt)
    e_test, _, _ = ER.classify(test_P, test_gt)
    d_sel, tot_sel = errs_per_image(e_sel, len(names))
    d_test, tot_test = errs_per_image(e_test, len(test_gt["names"]))
    part_arr = np.array([part_of[n] for n in names])
    rows = []
    for part in dict.fromkeys(part_arr):
        m = part_arr == part
        row = {"phần": part, "ảnh": int(m.sum()), "lỗi/ảnh": float(tot_sel[m].mean()),
               "lỗi/ảnh test": float(tot_test.mean())}
        for u in weaknesses:
            k = (u["type"], u["group"])
            a = float(d_sel[k][m].mean()) if k in d_sel else 0.0
            b = float(d_test[k].mean()) if k in d_test else 0.0
            row[f"{u['type']}×{u['group']}"] = {"chọn": a, "test": b, "hệ số": (a / b) if b > 0 else None}
        rows.append(row)
    return rows


# ------------------------------------------------------------------ mở nhãn, mô tả
def reveal(lines):
    for l in lines:
        rel = Path(rel_of(l)).with_suffix(".txt")
        dst = DS / "labels" / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DS / "pool_labels_hidden" / rel, dst)


def describe(lines):
    c = Counter()
    tags = profile()
    for l in lines:
        f = (DS / "labels" / rel_of(l)).with_suffix(".txt")
        lab = np.loadtxt(f, ndmin=2) if f.stat().st_size > 1 else np.zeros((0, 5))
        c["vật"] += len(lab)
        for k in lab[:, 0].astype(int):
            c[CLASSES[k]] += 1
        t = tags[name_of(l)]
        c["ảnh đêm"] += t["timeofday"] == "night"
        c["ảnh trời xấu"] += wx_group(t["weather"]) == "xấu"
        c["ảnh đông"] += len(lab) > 25
    c["lớp yếu"] = c["rider"] + c["motorcycle"] + c["bicycle"]
    c["truck+bus"] = c["truck"] + c["bus"]
    return dict(c)


def stratified_old(lines, n, seed):
    """Bốc n ảnh cũ theo tầng (thời điểm × thời tiết × mật độ theo nhãn thật, vì ảnh cũ đã có nhãn)."""
    from split import stratified
    tags = profile()
    rows = []
    for l in lines:
        t = tags[name_of(l)]
        rows.append({"line": l, "stratum": (tod_group(t["timeofday"]), wx_group(t["weather"]), dens_group(int(t["n_boxes"])))})
    if n >= len(rows):
        return lines
    return [r["line"] for r in stratified(rows, n, random.Random(seed))]


# ------------------------------------------------------------------ vòng lặp
def round_dir(ctx, branch, r):
    d = ctx.out / "vong" / branch / f"r{r}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def selected_before(ctx, branch, r):
    out = []
    for k in range(1, r):
        out += read_list(round_dir(ctx, branch, k) / "selected.txt")
    return out


def model_name(branch, r):
    return "m0" if r == 0 else f"{branch}_r{r}"


def remaining_pool(ctx, branch, r):
    taken = set(selected_before(ctx, branch, r))
    return [l for l in read_list(ctx.list_file("pool")) if l not in taken]


def history_m2(ctx, r):
    """{(type, group): [số lỗi trên test của model trước khi nhắm, ..., số lỗi hiện tại]} cho các điểm yếu M2 đã nhắm."""
    hist = {}
    for k in range(1, r):
        f = round_dir(ctx, "m2", k) / "selection.json"
        if not f.exists():
            continue
        for u in json.loads(f.read_text(encoding="utf-8"))["weaknesses"]:
            hist.setdefault((u["type"], u["group"]), []).append(k)
    out = {}
    for key, rounds in hist.items():
        seq = []
        for k in range(0, r):
            j = ctx.out / f"loi_{model_name('m2', k)}.json"
            if j.exists():
                seq.append(json.loads(j.read_text(encoding="utf-8"))["by_type_group"].get(f"{key[0]}|{key[1]}", 0))
        out[key] = {"rounds": rounds, "counts": seq}
    return out


def last_hits_m2(ctx, r):
    """{(type, group): hệ số trúng} của phần ảnh từng điểm yếu M2 ở vòng r-1 (như NHAT_KY tính)."""
    f = round_dir(ctx, "m2", r - 1) / "selection.json" if r > 1 else None
    if f is None or not f.exists():
        return {}
    j = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for u in j["weaknesses"]:
        w = f"{u['type']}×{u['group']}"
        for row in j.get("hit", []):
            if row["phần"] == f"điểm yếu {w}" and row.get(w, {}).get("hệ số") is not None:
                out[(u["type"], u["group"])] = row[w]["hệ số"]
    return out


def phan_tich(ctx, r):
    """Phiếu phân tích trước vòng r cho M2 (người đọc rồi chốt điểm yếu). Ghi PHAN_TICH_VONG_<r>.md."""
    prev = model_name("m2", r - 1)
    w = ctx.weights("m2", r - 1)
    P = EV.predict(ctx, w, prev, "test")
    gt = ctx.gt("test")
    remain = remaining_pool(ctx, "m2", r)
    preds = predict_pool(ctx, w, remain)
    errs, n_obj, n_tp = ER.classify(P, gt)
    by_tg = Counter((e["type"], e["group"]) for e in errs)
    by_t = Counter(e["type"] for e in errs)
    dump_json({"model": prev, "n_tp": n_tp, "by_type": dict(by_t),
               "by_type_group": {f"{t}|{g}": n for (t, g), n in by_tg.items()}, "n_obj": dict(n_obj)},
              ctx.out / f"loi_{prev}.json")
    hist = history_m2(ctx, r)
    hits = last_hits_m2(ctx, r)
    units, cands, min_err = ER.rank_v2(errs, n_obj, preds, need_per_weakness(ctx), ctx.scale, hist, hits, r)
    chain = [model_name("m2", k) for k in range(0, r)]
    for nm, k in zip(chain, range(0, r)):
        EV.predict(ctx, ctx.weights("m2", k), nm, "test")
    pt = EV.point(ctx, "test", chain)
    md = [f"# Phiếu phân tích trước vòng {r} · M2 · {ctx.label}", "",
          f"Model hiện tại: **{prev}**. Mọi số đo trên **test** ({len(gt['names'])} ảnh, {sum(n_obj.values())} vật). "
          "Val niêm phong, không dùng ở đây.", ""]
    # A. tiến trình theo lớp
    md += ["## A. Model qua các vòng (test)", "", "| Chỉ số | " + " | ".join(chain) + " |", "|---|" + "---:|" * len(chain)]
    rows = [("mAP50 tổng", "Tổng thể", "mAP50"), ("Precision@0,25", "Tổng thể", "precision"),
            ("Recall@0,25", "Tổng thể", "recall")]
    rows += [(f"AP50 nhóm {g}", f"Nhóm {g}: mAP50", "mAP50") for g in ER.GROUPS]
    rows += [(f"Recall vật nhóm {g}", f"Nhóm {g}: vật", "recall") for g in ER.GROUPS]
    for lab, unit, met in rows:
        md.append(f"| {lab} | " + " | ".join(pct(pt.get((unit, nm, met))) for nm in chain) + " |")
    # B. điểm yếu đã nhắm
    if r > 1:
        last = json.loads((round_dir(ctx, "m2", r - 1) / "selection.json").read_text(encoding="utf-8"))
        before = json.loads((ctx.out / f"loi_{model_name('m2', r - 2)}.json").read_text(encoding="utf-8"))["by_type_group"]
        md += ["", f"## B. Điểm yếu đã nhắm ở vòng {r - 1} có giảm không", "",
               "| Điểm yếu | Lỗi trước | Lỗi sau | Thay đổi | Đã nhắm ở vòng |", "|---|---:|---:|---:|---|"]
        for u in last["weaknesses"]:
            k = f"{u['type']}|{u['group']}"
            a, b = before.get(k, 0), by_tg.get((u["type"], u["group"]), 0)
            md.append(f"| {u['type']} {ER.TYPES[u['type']]} × {u['group']} | {a} | {b} | "
                      f"{b - a:+d} ({100 * (b - a) / max(a, 1):+.0f}%) | {', '.join(map(str, hist.get((u['type'], u['group']), {}).get('rounds', [])))} |")
        md += ["", f"## C. Ảnh chọn ở vòng {r - 1} có trúng không", "",
               "Hệ số trúng = số lỗi đúng điểm yếu mỗi ảnh (model vòng trước, đếm sau khi mở nhãn) ÷ cùng con số trên test. "
               "> 1,5 là trúng; ≈ 1 là không hơn chọn bừa.", ""]
        ws = [f"{u['type']}×{u['group']}" for u in last["weaknesses"]]
        md += ["| Phần | Ảnh | Lỗi/ảnh (test) | " + " | ".join(ws) + " |", "|---|---:|---:|" + "---:|" * len(ws)]
        for row in last.get("hit", []):
            cells = []
            for wname in ws:
                h = row.get(wname, {})
                cells.append(f"{h.get('chọn', 0):.2f} / {h.get('test', 0):.2f} (×{h['hệ số']:.1f})" if h.get("hệ số") else "–")
            md.append(f"| {row['phần']} | {row['ảnh']} | {row['lỗi/ảnh']:.1f} ({row['lỗi/ảnh test']:.1f}) | " + " | ".join(cells) + " |")
        st = last["stats"]
        md += ["", f"Ảnh mới vòng {r - 1}: {st.get('vật', 0)} vật · lớp yếu {st['lớp yếu']} · truck+bus {st['truck+bus']} · "
               f"pedestrian {st.get('pedestrian', 0)} · ảnh đêm {st['ảnh đêm']} · ảnh đông {st['ảnh đông']}."]
        bt = before
        md += ["", "## D. Tác dụng phụ: 8 loại lỗi trước / sau", "", "| Loại lỗi | Trước | Sau | Thay đổi |", "|---|---:|---:|---:|"]
        b_type = Counter()
        for k, v in bt.items():
            b_type[k.split("|")[0]] += v
        for t, tn in ER.TYPES.items():
            md.append(f"| {t} {tn} | {b_type[t]} | {by_t[t]} | {by_t[t] - b_type[t]:+d} |")
    # E. xếp hạng
    md += ["", "## E. Xếp hạng điểm yếu (cách mới)", "",
           f"Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < {min_err} lỗi, không vượt mức chung, "
           f"pool có < {CFG['loop']['min_supply_factor']}× {need_per_weakness(ctx)} ảnh cần, đã nhắm ≥ 2 vòng mà lỗi "
           "không giảm ≥ 5%, hoặc vòng trước chọn không trúng (< ×1,5) và lỗi không giảm.", "",
           "| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for i, u in enumerate(units[:14], 1):
        hs = " → ".join(map(str, hist.get((u["type"], u["group"]), {}).get("counts", []))) if (u["type"], u["group"]) in hist else ""
        mark = " ★" if u in cands else ""
        md.append(f"| {i} | {u['type']} {ER.TYPES[u['type']]} × {u['group']}{mark} | {u['count']} | {100 * u['rate']:.1f}% | "
                  f"{u['excess']:.0f} | {u['impact']:.1f} | {u['fixable']} | {u['safety']} | {u['pool_candidates']} | {hs} | "
                  f"{u['priority']:.0f} | {'; '.join(x for x in (u['excluded'], u['note']) if x)} |")
    dx = de_xuat(ctx, r, units, pt, chain)
    md += ["", "**3 ứng viên (★):** " + "; ".join(f"{u['type']} × {u['group']}" for u in cands),
           "", "## F. Đề xuất chốt", "",
           "**Nhóm đề xuất:** " + "; ".join(f"{t} × {g}" for t, g in dx["chot"])
           + f" (lý do: `LY_DO_CHOT_VONG_{r}.md`).",
           "", f"Chạy theo đề xuất: `python src/cli.py chay --round {r} --tu-chot`. Chốt khác: "
           f"`python src/cli.py chay --round {r} --m2 " + " ".join(f'"{t}:{g}"' for t, g in dx["chot"]) + "`."]
    f = ctx.out / f"PHAN_TICH_VONG_{r}.md"
    f.write_text("\n".join(md) + "\n", encoding="utf-8")
    keep = ("type", "group", "count", "rate", "excess", "impact", "fixable", "safety", "pool_candidates", "priority",
            "excluded", "note", "rounds_targeted", "history", "last_hit")
    dump_json({"model": prev, "chain": chain,
               "candidates": [{k: u[k] for k in ("type", "group", "priority", "count", "excess")} for u in cands],
               "units": [{k: u[k] for k in keep} for u in units],
               "metrics": {lab: {nm: pt.get((unit, nm, met)) for nm in chain} for lab, unit, met in rows},
               "de_xuat": dx},
              ctx.out / f"PHAN_TICH_VONG_{r}.json")
    print("\n".join(md))
    return f


SIDE_DROP, SIDE_MULT = 0.01, 1.5      # nhóm tụt recall ≥ 1 điểm so với M0 → ưu tiên × 1,5


def de_xuat(ctx, r, units, pt, chain):
    """Nhóm đề xuất 2 điểm yếu cho M2 vòng r từ bảng xếp hạng v2, ghi LY_DO_CHOT_VONG_<r>.md.
    1. Nhóm có recall vật trên test tụt ≥ 1 điểm so với m0 → ưu tiên × 1,5.
    2. Xếp các điểm yếu ưu tiên > 0; lấy 2 điểm yếu khác nhóm lớp, tối đa 1 điểm yếu vật nhỏ (L3/L4).
    -> {"chot": [[type, group], ...], "tut": {...}, "xet": [...]}"""
    cur, m0 = chain[-1], chain[0]
    tut = {}
    for g in ER.GROUPS:
        a, b = pt.get((f"Nhóm {g}: vật", m0, "recall")), pt.get((f"Nhóm {g}: vật", cur, "recall"))
        if a is not None and b is not None and a == a and b == b and a - b >= SIDE_DROP:
            tut[g] = (a, b)
    rows = []
    for u in units:
        if u["priority"] <= 0:
            continue
        mult = SIDE_MULT if u["group"] in tut else 1.0
        rows.append({**u, "adj": u["priority"] * mult, "boost": mult > 1})
    rows.sort(key=lambda x: (-x["adj"], -x["excess"]))
    chosen, why_not = [], {}
    for x in rows:
        if len(chosen) == 2:
            why_not.setdefault(id(x), "ưu tiên thấp hơn 2 điểm yếu đã chọn")
            continue
        if any(c["group"] == x["group"] for c in chosen):
            why_not[id(x)] = "trùng nhóm lớp với điểm yếu đã chọn"
        elif x["type"] in ("L3", "L4") and any(c["type"] in ("L3", "L4") for c in chosen):
            why_not[id(x)] = "đã có 1 điểm yếu vật nhỏ (L3/L4)"
        else:
            chosen.append(x)
    relax = ""
    if len(chosen) < 2:                     # thiếu ứng viên: nới lần lượt luật vật nhỏ rồi luật khác nhóm
        for x in rows:
            if x not in chosen and not any(c["group"] == x["group"] for c in chosen) and len(chosen) < 2:
                chosen.append(x); relax = "Không đủ ứng viên nên bỏ giới hạn 1 điểm yếu vật nhỏ."
        for x in rows:
            if x not in chosen and len(chosen) < 2:
                chosen.append(x); relax = "Không đủ ứng viên khác nhóm nên cho chọn 2 điểm yếu cùng nhóm."
    if len(chosen) < 2:                     # vẫn thiếu: lấy điểm yếu bị loại có lỗi vượt lớn nhất
        rest = sorted([u for u in units if u["excess"] > 0 and all(u is not c and (u["type"], u["group"]) != (c["type"], c["group"]) for c in chosen)],
                      key=lambda u: -u["excess"] * u["fixable"] * u["safety"])
        for u in rest[: 2 - len(chosen)]:
            chosen.append({**u, "adj": 0.0, "boost": False})
        relax = "Không đủ điểm yếu có ưu tiên > 0 nên lấy điểm yếu bị loại có lỗi vượt lớn nhất."
    ids = {(c["type"], c["group"]) for c in chosen}
    f1 = lambda v: "–" if v is None or v != v else f"{100 * v:.1f}"
    md = [f"# Lý do chốt điểm yếu M2 · vòng {r} · {ctx.label} · Nhóm chốt", "",
          f"Model hiện tại: **{cur}**, đo trên test. Bảng xếp hạng đầy đủ ở `PHAN_TICH_VONG_{r}.md` mục E.", "",
          "Cách chốt: lấy các điểm yếu có ưu tiên > 0 (đã loại điểm yếu ít lỗi, không vượt mức chung, pool thiếu ảnh, "
          "nhắm 2 vòng mà lỗi không giảm, hoặc vòng trước chọn ảnh không trúng mà lỗi không giảm). Nhóm lớp đang tụt "
          "recall ≥ 1 điểm so với m0 được nhân ưu tiên × 1,5. Chọn 2 điểm yếu khác nhóm lớp, tối đa 1 điểm yếu vật nhỏ (L3/L4).",
          "", "## Chốt", ""]
    for i, x in enumerate(chosen, 1):
        hs = " → ".join(map(str, x.get("history") or [])) or "chưa nhắm vòng nào"
        rt = ", ".join(map(str, x.get("rounds_targeted") or []))
        md += [f"{i}. **{x['type']} {ER.TYPES[x['type']]} × {x['group']}**",
               f"   - {x['count']} lỗi trên test ({100 * x['rate']:.1f}% số vật nhóm), lỗi vượt mức chung {x['excess']:.0f} "
               f"→ ảnh hưởng {x['impact']:.1f}% tổng lỗi vượt",
               f"   - Sửa được {x['fixable']}/3, an toàn {x['safety']}/3, pool còn {x['pool_candidates']} ảnh có nhóm này",
               f"   - Ưu tiên {x['priority']:.0f}" + (f" × 1,5 (nhóm {x['group']} đang tụt recall) = **{x['adj']:.0f}**"
                                                       if x["boost"] else f" (không nhân 1,5) = **{x['adj']:.0f}**"),
               f"   - Lịch sử lỗi (m0 → vòng trước): {hs}" + (f"; đã nhắm ở vòng {rt}" if rt else "")]
        if x.get("note"):
            md.append(f"   - Lưu ý: {x['note']}")
        if x.get("excluded"):
            md.append(f"   - Lưu ý: điểm yếu này bị loại ở bảng E ({x['excluded']}), chỉ lấy vì thiếu ứng viên")
    if relax:
        md += ["", relax]
    md += ["", "## Ứng viên bị bỏ", "", "| Điểm yếu | Lỗi | Ưu tiên | Lý do bỏ |", "|---|---:|---:|---|"]
    shown = 0
    for x in rows:
        if (x["type"], x["group"]) in ids:
            continue
        md.append(f"| {x['type']} × {x['group']} | {x['count']} | {x['adj']:.0f}{' (×1,5)' if x['boost'] else ''} | "
                  f"{why_not.get(id(x), 'ưu tiên thấp hơn')}{'; ' + x['note'] if x.get('note') else ''} |")
        shown += 1
        if shown >= 6:
            break
    ex = [u for u in units if u["excluded"] and u["excess"] > 0 and (u["type"], u["group"]) not in ids]
    ex.sort(key=lambda u: -u["impact"] * u["fixable"] * u["safety"])
    for u in ex[:6]:
        md.append(f"| {u['type']} × {u['group']} | {u['count']} | 0 | bị loại: {u['excluded']} |")
    md += ["", "## Nhóm đang tụt so với m0 (recall vật trên test)", ""]
    if tut:
        md += [f"- {g}: {f1(a)} → {f1(b)} ({100 * (b - a):+.1f} điểm)" for g, (a, b) in tut.items()]
    else:
        md.append("- Không nhóm nào tụt ≥ 1 điểm.")
    md += ["", "## Kỳ vọng vòng sau", ""]
    for x in chosen:
        exp = "nhỏ (vật nhỏ khó sửa bằng thêm ảnh)" if x["type"] in ("L3", "L4") else "giảm rõ, khoảng 5–15%"
        md.append(f"- {x['type']} × {x['group']}: lỗi đang {x['count']}, kỳ vọng {exp}. Phần ảnh điểm yếu nên trúng ≥ ×1,5; "
                  "nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.")
    if tut:
        md.append("- Các nhóm đang tụt (" + ", ".join(tut) + ") nên không tụt thêm.")
    f = ctx.out / f"LY_DO_CHOT_VONG_{r}.md"
    f.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"chot": [[x["type"], x["group"]] for x in chosen], "file": f.name,
            "tut": {g: [a, b] for g, (a, b) in tut.items()}, "relax": relax,
            "xet": [{k: x[k] for k in ("type", "group", "count", "priority", "adj", "boost")} for x in rows[:10]]}


def de_xuat_da_luu(ctx, r):
    """Đọc đề xuất đã ghi trong PHAN_TICH_VONG_<r>.json, chưa có thì None."""
    f = ctx.out / f"PHAN_TICH_VONG_{r}.json"
    if not f.exists():
        return None
    dx = json.loads(f.read_text(encoding="utf-8")).get("de_xuat")
    return [tuple(x) for x in dx["chot"]] if dx else None


def analyze_prev_v1(ctx, branch, r, remain):
    """M1: phân loại lỗi + quy tắc tự chọn (giữ nguyên v1)."""
    w = ctx.weights(branch, r - 1)
    nm = model_name(branch, r - 1)
    P = EV.predict(ctx, w, nm, "test")
    preds = predict_pool(ctx, w, remain)
    s = ER.analyze(ctx, P, ctx.gt("test"), nm, preds, need_per_weakness(ctx))
    return s["chosen"], preds, P


def run_round(ctx, branch, r, weaknesses=None, workers=None, how=None):
    """Một vòng cho một nhánh.
    M1: weaknesses=None → quy tắc tự chọn, điểm ảnh v1 (như bản đầu).
    M2 (v2): weaknesses = [("L1","xe lớn"), ("L7","lớp yếu")] do người chốt (how mặc định "người chốt") hoặc nhóm
             chốt theo de_xuat (how="Nhóm chốt"); điểm ảnh theo loại lỗi.
    Bản đầu (ctx.variant == ''): M2 cũng tự chọn, điểm v1."""
    d = round_dir(ctx, branch, r)
    prev_w = ctx.weights(branch, r - 1)
    assert Path(prev_w).exists(), f"chưa có model vòng trước: {prev_w}"
    before = selected_before(ctx, branch, r)
    remain = remaining_pool(ctx, branch, r)
    v2 = branch == "m2" and ctx.variant.startswith("v2")
    t0 = time.time()
    if not (d / "selected.txt").exists():
        if v2:
            assert weaknesses, "M2 cần điểm yếu do người chốt (xem PHAN_TICH_VONG_<r>.md)"
            weak = [{"type": t, "group": g, "cond": "khó" if t == "L6" else None} for t, g in weaknesses]
            nm = model_name(branch, r - 1)
            P = EV.predict(ctx, prev_w, nm, "test")
            preds = predict_pool(ctx, prev_w, remain)
            how = how or "người chốt"
        elif weaknesses:
            weak = [{"type": t, "group": g, "cond": "khó" if t == "L6" else None} for t, g in weaknesses]
            nm = model_name(branch, r - 1)
            P = EV.predict(ctx, prev_w, nm, "test")
            preds = predict_pool(ctx, prev_w, remain)
            how = "chọn tay"
        else:
            weak, preds, P = analyze_prev_v1(ctx, branch, r, remain)
            how = "tự động"
        sel, comp, part_of = select(ctx, prev_w, remain, preds, weak, seed=CFG["seed"] + 1000 * r,
                                    mode="v2" if v2 else "v1")
        assert len(set(sel)) == budget(ctx)
        reveal(sel)
        write_list(d / "selected.txt", sel)
        st = describe(sel)
        hit = hit_rate(ctx, preds, sel, part_of, weak, P, ctx.gt("test"))
        dump_json({"weaknesses": weak, "how": how, "composition": comp, "stats": st, "hit": hit,
                   "seconds": time.time() - t0}, d / "selection.json")
        hs = "; ".join(f"{k}: ×{v['hệ số']:.1f}" for row in hit if row["phần"].startswith("điểm yếu")
                       for k, v in row.items() if isinstance(v, dict) and v.get("hệ số") and k in row["phần"])
        ctx.log(f"\n### Vòng {r} · {branch.upper()} · {time.strftime('%H:%M %d/%m')}\n"
                f"- Điểm yếu ({how}): {'; '.join(u['type'] + ' × ' + u['group'] for u in weak)}\n- Thành phần: {comp}\n"
                f"- Hệ số trúng: {hs or '–'}\n"
                f"- {len(sel)} ảnh mới có: {st.get('vật', 0)} vật; lớp yếu {st['lớp yếu']} (xe máy {st.get('motorcycle', 0)}, "
                f"rider {st.get('rider', 0)}, xe đạp {st.get('bicycle', 0)}); truck {st.get('truck', 0)}, bus {st.get('bus', 0)}, "
                f"pedestrian {st.get('pedestrian', 0)}; ảnh đêm {st['ảnh đêm']}, trời xấu {st['ảnh trời xấu']}, "
                f"ảnh đông {st['ảnh đông']} · chọn mất {time.time() - t0:.0f}s")
    new = read_list(d / "selected.txt")
    if branch == "m2":
        old_src = read_list(ctx.list_file("train")) + before
        old = stratified_old(old_src, int(round(L["old_ratio_m2"] * len(new))), CFG["seed"] + r)
    else:
        old = []
    ft_list = ctx.list_file(f"{branch}_r{r}_ft")
    write_list(ft_list, new + old)
    run = train_round(ctx, branch, r, ft_list, workers)
    n, be, m50, m5095 = best_row(run)
    ctx.log(f"- Fine-tune {len(new)} mới + {len(old)} cũ = {len(new) + len(old)} ảnh, {n} epoch: "
            f"test mAP50 {100 * m50:.1f}% (epoch {be}) · tổng {(time.time() - t0) / 60:.0f} phút")
    # phân loại lỗi model vừa train (cho phiếu vòng sau và báo cáo)
    nm = model_name(branch, r)
    Pn = EV.predict(ctx, ctx.weights(branch, r), nm, "test")
    errs, n_obj, n_tp = ER.classify(Pn, ctx.gt("test"))
    dump_json({"model": nm, "n_tp": n_tp, "by_type": dict(Counter(e["type"] for e in errs)),
               "by_type_group": {f"{t}|{g}": c for (t, g), c in Counter((e["type"], e["group"]) for e in errs).items()},
               "n_obj": dict(n_obj)}, ctx.out / f"loi_{nm}.json")
    return run


def train_round(ctx, branch, r, ft_list, workers=None):
    name = f"{branch}_r{r}"
    run = ctx.runs / name
    if (run / "DONE").exists():
        return run
    if run.exists():
        shutil.rmtree(run)     # vòng ngắn (12 epoch): bị ngắt thì train lại cả vòng cho đơn giản
    from ultralytics import YOLO
    t = L["train"]
    data = yaml_data(DS / f"{ctx.tag}_data_{name}.yaml", ft_list, ctx.list_file("test"))
    model = YOLO(str(ctx.weights(branch, r - 1)))
    model.add_callback("on_fit_epoch_end", Progress(f"{name} · {ctx.label}"))
    model.train(data=str(data), project=str(ctx.runs), name=name, exist_ok=True, imgsz=M["imgsz"], batch=M["batch"],
                epochs=t["epochs"], optimizer=M["optimizer"], lr0=t["lr0"], lrf=t["lrf"],
                warmup_epochs=t["warmup_epochs"], cos_lr=t["cos_lr"], close_mosaic=t["close_mosaic"],
                freeze=t.get("freeze"), patience=t["epochs"], amp=M["amp"], seed=CFG["seed"], deterministic=True,
                workers=workers or M["workers"], plots=True, verbose=False)
    (run / "DONE").write_text("ok", encoding="utf-8")
    return run


def run_all(ctx, rounds=None, branches=None, overrides=None, workers=None):
    """Chạy liền các vòng (bản đầu, tự chọn). overrides = {(branch, r): [("L7","lớp yếu"), ...]}."""
    rounds = rounds or L["rounds"]
    for r in range(1, rounds + 1):
        for b in branches or L["branches"]:
            run_round(ctx, b, r, (overrides or {}).get((b, r)), workers)
