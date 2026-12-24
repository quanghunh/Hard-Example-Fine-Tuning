"""Bước 7: một vòng active learning cho một hay nhiều nhánh.

Mỗi vòng, mỗi nhánh: (1) chạy model vòng trước trên pool còn lại → (2) chọn 500 ảnh → (3) mở nhãn 500 ảnh đó
→ (4) train tiếp từ model vòng trước trên TOÀN BỘ ảnh đã có nhãn (base + mọi ảnh đã chọn) → (5) chấm trên test và dev.
Chạy lại cùng lệnh: bước nào xong rồi sẽ bỏ qua (chạy tiếp được nếu bị ngắt).

Ví dụ (vòng 1, điểm yếu đã chốt):
  python scripts\\al_round.py --round 1 --branches random targeted oracle ^
         --weakness rider,motorcycle,bicycle truck,bus

Nhánh:
  random    : 500 ảnh ngẫu nhiên.
  targeted  : 300 ảnh nhắm điểm yếu + 150 ảnh model không chắc + 50 ngẫu nhiên. KHÔNG đọc nhãn pool.
  oracle    : như targeted nhưng điểm của ảnh tính từ NHÃN THẬT (mức trần).
  random2   : như random, seed khác (đo dao động).
"""
import argparse, csv, gzip, hashlib, json, pickle, shutil, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from bdd_stream import CLASSES

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
AL = CFG["active_learning"]
LISTS = ROOT / "data" / "prepared" / "lists"
HIDDEN = ROOT / "data" / "prepared" / "pool_labels_hidden"
LABELS_VISIBLE = ROOT / "data" / "bdd100k" / "images_hf" / "labels" / "100k"
ALDIR = ROOT / "data" / "prepared" / "al"
RUNS = ROOT / "runs" / "al"
M0 = ROOT / "runs" / "m0_full" / "weights" / "best.pt"
PROFILE = ROOT / "results" / "profile.csv"
LOG = ROOT / "results" / "NHAT_KY_VONG_LAP.md"
W, H = 1280, 720


# ------------------------------------------------------------------ tiện ích
def read_list(p):
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def rel_of(path):
    """C:/.../images/100k/train/train_001/x.jpg -> train/train_001/x.jpg"""
    return path.replace("\\", "/").split("/100k/", 1)[1]


def name_of(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def log(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def prev_weights(branch, r):
    return M0 if r == 1 else RUNS / f"{branch}_r{r - 1}" / "weights" / "best.pt"


def selected_before(branch, r):
    out = []
    for k in range(1, r):
        out += read_list(ALDIR / branch / f"r{k}" / "selected.txt")
    return out


def strata_tags():
    tags = {}
    for row in csv.DictReader(open(PROFILE, encoding="utf-8")):
        tod = {"night": "Đêm", "dawn/dusk": "BMHH"}.get(row["timeofday"], "Ngày")
        wx = ("xấu" if row["weather"] in ("rainy", "snowy", "foggy")
              else "không rõ" if row["weather"] == "undefined" else "tốt")
        tags[row["image"]] = (tod, wx, row["weather"], row["timeofday"], row["scene"])
    return tags


def hidden_labels(path):
    f = (HIDDEN / rel_of(path)).with_suffix(".txt")
    a = np.loadtxt(f, ndmin=2) if f.stat().st_size else np.zeros((0, 5))
    return a  # cls cx cy w h (chuẩn hóa)


# ------------------------------------------------------------------ dự đoán trên pool (có ảnh lật)
def predict_pool(weights, paths, cache, batch=16, chunk=64):
    """-> dict name -> {'o': (n,6) [x1,y1,x2,y2,conf,cls], 'f': (m,6) đã lật về toạ độ gốc}"""
    if cache.exists():
        return pickle.load(gzip.open(cache, "rb"))
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out, t0 = {}, time.time()
    conf = AL["predict_conf"]
    for s in range(0, len(paths), chunk):
        ps = paths[s:s + chunk]
        ims = [cv2.imread(p) for p in ps]
        fl = [np.ascontiguousarray(im[:, ::-1]) for im in ims]
        res = model.predict(ims + fl, imgsz=CFG["model"]["imgsz"], conf=conf, iou=0.7, max_det=300,
                            half=True, batch=batch, verbose=False)
        for k, p in enumerate(ps):
            o = res[k].boxes.data.cpu().numpy()[:, :6]
            f = res[k + len(ps)].boxes.data.cpu().numpy()[:, :6].copy()
            if len(f):
                x1 = W - f[:, 2]; x2 = W - f[:, 0]
                f[:, 0], f[:, 2] = x1, x2
            out[name_of(p)] = {"o": o.astype(np.float32), "f": f.astype(np.float32)}
        done = s + len(ps)
        print(f"\r  dự đoán pool {done}/{len(paths)} · {done / (time.time() - t0):.0f} ảnh/s", end="", flush=True)
    print()
    pickle.dump(out, gzip.open(cache, "wb"))
    return out


def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


# ------------------------------------------------------------------ điểm của ảnh
def uncertainty_score(pr, topk):
    """Entropy độ tự tin + độ lệch giữa ảnh gốc và ảnh lật, trung bình top-k hộp."""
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
    s = np.sort(0.5 * (ent + inc))[::-1][:topk]
    return float(s.mean())


def weakness_score_pred(pr, weak_cls):
    """Không dùng nhãn: tổng độ tự tin của các hộp dự đoán thuộc lớp điểm yếu."""
    o = pr["o"]
    return float(o[np.isin(o[:, 5], weak_cls), 4].sum()) if len(o) else 0.0


def oracle_scores(pr, lab, weak_cls):
    """Dùng nhãn thật: (số vật lớp điểm yếu, độ khó FN + 0,5 FP ở conf 0,25 như đợt trước)."""
    n_weak = float(np.isin(lab[:, 0], weak_cls).sum())
    gt = np.c_[(lab[:, 1] - lab[:, 3] / 2) * W, (lab[:, 2] - lab[:, 4] / 2) * H,
               (lab[:, 1] + lab[:, 3] / 2) * W, (lab[:, 2] + lab[:, 4] / 2) * H]
    o = pr["o"][pr["o"][:, 4] >= CFG["eval"]["conf_for_counts"]]
    tp = 0
    if len(o) and len(gt):
        iou = iou_mat(o[:, :4], gt)
        iou[o[:, 5][:, None] != lab[:, 0][None, :]] = 0
        used = np.zeros(len(gt), bool)
        for i in np.argsort(-o[:, 4]):
            row = np.where(used, -1, iou[i]); j = row.argmax()
            if row[j] >= 0.5:
                used[j] = True; tp += 1
    fn, fp = len(gt) - tp, len(o) - tp
    return n_weak, fn + 0.5 * fp


# ------------------------------------------------------------------ đa dạng
def k_center(names, feats, k, strata, cap):
    """Chọn k ảnh trải đều trong không gian đặc trưng; mỗi tầng tối đa cap ảnh."""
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
        v = model.embed(paths[s:s + batch], imgsz=CFG["model"]["imgsz"], verbose=False)
        out += [x.cpu().numpy().ravel() for x in v]
    return np.stack(out)


def pick_diverse(weights, cand, k, path_of, stratum_of):
    if len(cand) <= k:
        return cand
    feats = embed(weights, [path_of[n] for n in cand])
    return k_center(cand, feats, k, [stratum_of[n] for n in cand], cap=max(1, int(AL["max_share_per_stratum"] * k)))


# ------------------------------------------------------------------ chọn ảnh
def select(branch, r, groups, out_dir, seed):
    pool = read_list(LISTS / "pool.txt")
    taken = set(selected_before(branch, r))
    remain = [p for p in pool if p not in taken]
    budget = AL["budget_per_round"]
    rng = np.random.default_rng(seed)
    if branch.startswith("random"):
        sel = list(rng.choice(remain, budget, replace=False))
        return sel, {"random": len(sel)}

    weights = prev_weights(branch, r)
    path_of = {name_of(p): p for p in remain}
    names = list(path_of)
    key = hashlib.md5((str(weights) + "|" + "|".join(remain)).encode()).hexdigest()[:12]
    (ALDIR / "_cache").mkdir(parents=True, exist_ok=True)
    preds = predict_pool(weights, remain, ALDIR / "_cache" / f"pool_pred_{key}.pkl.gz")   # dùng chung nếu cùng model
    tags = strata_tags()
    n_hi = {n: int((preds[n]["o"][:, 4] >= 0.25).sum()) for n in names}
    if branch == "targeted":     # mật độ ước từ dự đoán (không dùng nhãn)
        dens = {n: n_hi[n] for n in names}
    else:                        # oracle được xem nhãn
        labs = {n: hidden_labels(path_of[n]) for n in names}
        dens = {n: len(labs[n]) for n in names}
    stratum_of = {n: tags[n][:2] + ("thưa" if dens[n] <= 10 else "vừa" if dens[n] <= 25 else "đông",) for n in names}

    split = AL["targeted_split"]
    parts = []                    # (tên phần, số ảnh, điểm từng ảnh)
    kw = [split["weakness"] // len(groups)] * len(groups)
    kw[0] += split["weakness"] - sum(kw)
    all_weak = sorted({c for g in groups for c in g})
    for g, k in zip(groups, kw):  # chia đều 300 ảnh cho từng điểm yếu
        gname = "điểm yếu " + "+".join(CLASSES[c] for c in g)
        if branch == "targeted":
            parts.append((gname, k, {n: weakness_score_pred(preds[n], g) for n in names}))
        else:
            parts.append((gname, k, {n: oracle_scores(preds[n], labs[n], g)[0] for n in names}))
    if branch == "targeted":
        parts.append(("không chắc chắn", split["uncertainty"],
                      {n: uncertainty_score(preds[n], AL["topk_box_mean"]) for n in names}))
    else:
        parts.append(("khó (FN+0,5FP, nhãn thật)", split["uncertainty"],
                      {n: oracle_scores(preds[n], labs[n], all_weak)[1] for n in names}))

    chosen, comp = [], {}
    f = AL["candidate_factor"]
    for part, k, scores in parts:
        left = [n for n in names if n not in set(chosen)]
        cand = sorted(left, key=lambda n: -scores[n])[: f * k]
        cand = [n for n in cand if scores[n] > 0] or cand
        got = pick_diverse(weights, cand, k, path_of, stratum_of)
        chosen += got
        comp[part] = len(got)
    left = [n for n in names if n not in set(chosen)]
    k = budget - len(chosen)
    chosen += list(rng.choice(left, k, replace=False))
    comp["random"] = k
    return [path_of[n] for n in chosen], comp


# ------------------------------------------------------------------ mở nhãn, train, chấm
def reveal(paths):
    for p in paths:
        rel = Path(rel_of(p)).with_suffix(".txt")
        dst = LABELS_VISIBLE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HIDDEN / rel, dst)


def describe(paths):
    """Thống kê ảnh đã chọn (đọc nhãn SAU khi đã mở, chỉ để báo cáo)."""
    c = Counter()
    tags = strata_tags()
    for p in paths:
        lab = np.loadtxt((LABELS_VISIBLE / rel_of(p)).with_suffix(".txt"), ndmin=2)
        c["vật"] += len(lab)
        for k in lab[:, 0].astype(int):
            c[CLASSES[k]] += 1
        t = tags[name_of(p)]
        c["ảnh đêm"] += t[3] == "night"
        c["ảnh trời xấu"] += t[1] == "xấu"
        c["ảnh đông"] += len(lab) > 25
    return c


def train(branch, r, labeled_list, workers):
    run = RUNS / f"{branch}_r{r}"
    if (run / "weights" / "best.pt").exists() and (run / "DONE").exists():
        return run
    from ultralytics import YOLO
    rt = AL["round_train"]
    data = ALDIR / branch / f"r{r}" / "data.yaml"
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    data.write_text(f"train: {labeled_list.as_posix()}\nval: {(LISTS / 'dev.txt').as_posix()}\n"
                    f"nc: {len(CLASSES)}\nnames:\n{names}\n", encoding="utf-8")
    model = YOLO(str(prev_weights(branch, r)))
    model.train(data=str(data), project=str(RUNS), name=f"{branch}_r{r}", exist_ok=True,
                imgsz=CFG["model"]["imgsz"], batch=CFG["model"]["batch"], epochs=rt["epochs"],
                optimizer=CFG["model"]["optimizer"], lr0=rt["lr0"], lrf=rt["lrf"],
                warmup_epochs=rt["warmup_epochs"], cos_lr=rt["cos_lr"], close_mosaic=rt["close_mosaic"],
                patience=rt["epochs"], amp=CFG["model"]["amp"], seed=CFG["seed"], deterministic=True,
                workers=workers, cache=False, plots=True, verbose=False)
    (run / "DONE").write_text("ok", encoding="utf-8")
    return run


def evaluate(branch, r, run):
    import eval_slices as E
    for s in ("test", "dev"):
        if not (E.OUT / f"pred_{branch}_r{r}_{s}.pkl.gz").exists():
            E.cmd_predict(argparse.Namespace(weights=str(run / "weights" / "best.pt"), name=f"{branch}_r{r}",
                                             set=s, imgsz=CFG["model"]["imgsz"], batch=16, chunk=64))


def run_branch(branch, r, groups, workers):
    weak_cls = sorted({c for g in groups for c in g})
    out = ALDIR / branch / f"r{r}"
    out.mkdir(parents=True, exist_ok=True)
    sel_f = out / "selected.txt"
    t0 = time.time()
    if not sel_f.exists():
        seed = (CFG["seed_random_extra"] if branch == "random2" else CFG["seed"]) + 1000 * r
        sel, comp = select(branch, r, groups, out, seed)
        assert len(set(sel)) == AL["budget_per_round"]
        reveal(sel)
        sel_f.write_text("\n".join(sel) + "\n", encoding="utf-8")
        st = describe(sel)
        (out / "selection.json").write_text(json.dumps({"composition": comp, "stats": st,
                                                        "weakness_classes": [CLASSES[c] for c in weak_cls]},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"\n### Vòng {r} · {branch} · {time.strftime('%H:%M %d/%m')}\n- Điểm yếu: "
            f"{', '.join(CLASSES[c] for c in weak_cls) or '–'}\n- Thành phần: {comp}\n"
            f"- 500 ảnh chọn có: {st['vật']} vật; xe máy {st['motorcycle']}, rider {st['rider']}, "
            f"xe đạp {st['bicycle']}, truck {st['truck']}, bus {st['bus']}; ảnh đêm {st['ảnh đêm']}, "
            f"trời xấu {st['ảnh trời xấu']}, ảnh đông {st['ảnh đông']} · chọn mất {time.time() - t0:.0f}s")
    labeled = out / "labeled.txt"
    labeled.write_text("\n".join(read_list(LISTS / "base.txt") + selected_before(branch, r) + read_list(sel_f))
                       + "\n", encoding="utf-8")
    t1 = time.time()
    run = train(branch, r, labeled, workers)
    rows = list(csv.DictReader(open(run / "results.csv", encoding="utf-8")))
    rows = [{k.strip(): v for k, v in x.items()} for x in rows]
    best = max(rows, key=lambda x: 0.1 * float(x["metrics/mAP50(B)"]) + 0.9 * float(x["metrics/mAP50-95(B)"]))
    evaluate(branch, r, run)
    log(f"- Train {len(read_list(labeled))} ảnh, {len(rows)} epoch ({(time.time() - t1) / 60:.0f} phút): "
        f"dev mAP50 {100 * float(best['metrics/mAP50(B)']):.1f}% (epoch {int(float(best['epoch']))})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--branches", nargs="+", default=["random", "targeted", "oracle"])
    ap.add_argument("--weakness", nargs="+", default=[],
                    help="các nhóm lớp điểm yếu, mỗi nhóm cách nhau dấu cách, lớp trong nhóm cách nhau dấu phẩy")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    groups = [sorted({CLASSES.index(c.strip()) for c in g.split(",") if c.strip()}) for g in a.weakness]
    if any(b in ("targeted", "oracle") for b in a.branches):
        assert groups, "nhánh targeted/oracle cần --weakness"
    if not LOG.exists():
        LOG.write_text("# Nhật ký vòng lặp active learning\n", encoding="utf-8")
    for b in a.branches:
        assert prev_weights(b, a.round).exists(), f"chưa có model vòng trước cho {b}: {prev_weights(b, a.round)}"
        run_branch(b, a.round, groups, a.workers)
    print("XONG vòng", a.round)


if __name__ == "__main__":
    main()
