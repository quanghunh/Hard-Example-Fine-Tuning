"""Bước 6/8: chấm model theo lát cắt, có khoảng tin cậy bootstrap.

Hai lệnh:
  1) predict (cần GPU, chạy trên PC) – chạy model trên một tập, lưu dự đoán:
       python scripts\\eval_slices.py predict --weights runs\\m0\\weights\\best.pt --name m0 --set test
  2) report (chỉ CPU) – tính chỉ số từng lát cắt cho 1 hay nhiều model, so với model tham chiếu:
       python scripts\\eval_slices.py report --set test --names m0 [random_r1 targeted_r1 ...] --ref m0

Cách chấm (giống nhau cho mọi model, chốt trước):
- Ghép dự đoán với nhãn: cùng lớp, IoU ≥ 0,5, tham lam theo độ tự tin giảm dần (kiểu COCO).
- mAP50: AP 101 điểm (như Ultralytics) trung bình trên các lớp có ≥ 10 vật trong lát cắt.
- recall@0,25 / precision@0,25: chỉ tính dự đoán có độ tự tin ≥ 0,25.
- Lát cắt cấp "ảnh": tính trên các ảnh thỏa điều kiện. Cấp "vật": recall của các vật thỏa điều kiện.
- Khoảng tin cậy 95%: lấy mẫu lại ẢNH của cả tập 1.000 lần (seed cố định), cùng một bộ mẫu cho mọi model
  → so sánh hai model là so sánh cặp (paired bootstrap).
"""
import argparse, csv, gzip, pickle, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bdd_stream import CLASSES, iter_frames, boxes_of

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "data" / "prepared" / "lists"
OUT = ROOT / "results" / "eval"
LABELS = ROOT / "data" / "bdd100k" / "labels"
PROFILE = ROOT / "results" / "profile.csv"
WEAK = [CLASSES.index(c) for c in ("rider", "motorcycle", "bicycle")]
IOU_T, CONF_T, MIN_GT_FOR_AP = 0.5, 0.25, 10
NO_AP = {CLASSES.index("train")}   # lớp train: 12 vật trên test, 7 trên base → không học/đo được, bỏ khỏi mAP
trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------- dữ liệu
def set_images(set_name):
    paths = [l.strip() for l in open(LISTS / f"{set_name}.txt", encoding="utf-8") if l.strip()]
    return paths, [p.replace("\\", "/").rsplit("/", 1)[-1] for p in paths]


def load_gt(set_name):
    """-> dict: names, img (n,), cls (n,), xyxy (n,4), occ (n,)  (đọc JSON gốc một lần rồi lưu cache)."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"gt_{set_name}.pkl.gz"
    if cache.exists():
        return pickle.load(gzip.open(cache, "rb"))
    _, names = set_images(set_name)
    idx = {n: i for i, n in enumerate(names)}
    src = "val" if set_name in ("test", "holdout") else "train"
    rows = [None] * len(names)
    t0 = time.time()
    for fr in iter_frames(LABELS / f"bdd100k_labels_images_{src}.json"):
        i = idx.get(fr.get("name"))
        if i is not None:
            rows[i] = boxes_of(fr)
    assert all(r is not None for r in rows), "thiếu nhãn cho một số ảnh"
    img = np.concatenate([np.full(len(r), i, np.int32) for i, r in enumerate(rows)])
    arr = np.array([b for r in rows for b in r], dtype=np.float64)
    gt = {"names": names, "img": img, "cls": arr[:, 0].astype(np.int16),
          "xyxy": arr[:, 1:5].astype(np.float32), "occ": arr[:, 5].astype(bool)}
    pickle.dump(gt, gzip.open(cache, "wb"))
    print(f"GT {set_name}: {len(names)} ảnh, {len(img)} vật ({time.time()-t0:.0f}s)")
    return gt


def load_tags(names):
    want = set(names)
    tags = {}
    for r in csv.DictReader(open(PROFILE, encoding="utf-8")):
        if r["image"] in want:
            tags[r["image"]] = r
    return [tags[n] for n in names]


def slice_defs(gt, tags):
    """-> list[(tên, cấp, mask)]: cấp 'ảnh' -> mask trên ảnh; cấp 'vật' -> mask trên vật."""
    n = len(gt["names"])
    size = np.sqrt((gt["xyxy"][:, 2] - gt["xyxy"][:, 0]) * (gt["xyxy"][:, 3] - gt["xyxy"][:, 1]))
    nb = np.bincount(gt["img"], minlength=n)
    nsmall = np.bincount(gt["img"], weights=size < 32, minlength=n)
    has = lambda cs: np.bincount(gt["img"], weights=np.isin(gt["cls"], cs), minlength=n) > 0
    tod = np.array([t["timeofday"] for t in tags])
    wx = np.array([t["weather"] for t in tags])
    scene = np.array([t["scene"] for t in tags])
    C = CLASSES.index
    return [
        ("Tổng thể", "ảnh", np.ones(n, bool)),
        ("Vật nhỏ (<32 px)", "vật", size < 32),
        ("Vật rất nhỏ (<16 px)", "vật", size < 16),
        ("Vật bị che", "vật", gt["occ"]),
        ("Vật lớp yếu (rider/xe máy/xe đạp)", "vật", np.isin(gt["cls"], WEAK)),
        ("Ảnh nhiều vật nhỏ (≥60% vật <32 px)", "ảnh", nsmall >= 0.6 * nb),
        ("Ảnh đông (>25 vật)", "ảnh", nb > 25),
        ("Ảnh thưa (≤10 vật)", "ảnh", nb <= 10),
        ("Có lớp yếu (rider/xe máy/xe đạp)", "ảnh", has(WEAK)),
        ("Có rider", "ảnh", has([C("rider")])),
        ("Có xe máy", "ảnh", has([C("motorcycle")])),
        ("Có xe đạp", "ảnh", has([C("bicycle")])),
        ("Có bus", "ảnh", has([C("bus")])),
        ("Đêm", "ảnh", tod == "night"),
        ("Bình minh/hoàng hôn", "ảnh", tod == "dawn/dusk"),
        ("Thời tiết xấu (mưa/tuyết/sương)", "ảnh", np.isin(wx, ["rainy", "snowy", "foggy"])),
        ("Cao tốc", "ảnh", scene == "highway"),
    ]


# ---------------------------------------------------------------- dự đoán
def cmd_predict(a):
    from ultralytics import YOLO
    model = YOLO(a.weights)
    paths, names = set_images(a.set)
    P = {"img": [], "cls": [], "conf": [], "xyxy": []}
    t0 = time.time()
    for s in range(0, len(paths), a.chunk):
        res = model.predict(paths[s:s + a.chunk], imgsz=a.imgsz, conf=0.001, iou=0.7, max_det=300,
                            half=True, batch=a.batch, verbose=False)
        for k, r in enumerate(res):
            b = r.boxes
            m = len(b)
            P["img"].append(np.full(m, s + k, np.int32))
            P["cls"].append(b.cls.cpu().numpy().astype(np.int16))
            P["conf"].append(b.conf.cpu().numpy().astype(np.float32))
            P["xyxy"].append(b.xyxy.cpu().numpy().astype(np.float32))
        done = min(s + a.chunk, len(paths))
        print(f"\r  {done}/{len(paths)} ảnh · {done / (time.time() - t0):.0f} ảnh/s", end="", flush=True)
    print()
    P = {k: np.concatenate(v) for k, v in P.items()}
    P["names"] = names
    P["weights"] = str(a.weights)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"pred_{a.name}_{a.set}.pkl.gz"
    pickle.dump(P, gzip.open(f, "wb"))
    print(f"Đã lưu {f} ({len(P['img'])} hộp)")


# ---------------------------------------------------------------- ghép
def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match(P, gt):
    """-> tp (mỗi dự đoán), gt_conf (độ tự tin của dự đoán khớp với mỗi vật, -1 nếu bị sót).
    Ghép tham lam theo conf giảm dần, nên kết quả ở mọi ngưỡng conf đều là 'tiền tố' của lần ghép này."""
    tp = np.zeros(len(P["img"]), bool)
    gconf = np.full(len(gt["img"]), -1.0, np.float32)
    po = np.lexsort((-P["conf"], P["img"]))
    go = np.argsort(gt["img"], kind="stable")
    n = len(gt["names"])
    pb = np.searchsorted(P["img"][po], np.arange(n + 1))
    gb = np.searchsorted(gt["img"][go], np.arange(n + 1))
    for i in range(n):
        pi, gi = po[pb[i]:pb[i + 1]], go[gb[i]:gb[i + 1]]
        if len(pi) == 0 or len(gi) == 0:
            continue
        for c in np.intersect1d(P["cls"][pi], gt["cls"][gi]):
            pc, gc = pi[P["cls"][pi] == c], gi[gt["cls"][gi] == c]
            iou = iou_mat(P["xyxy"][pc], gt["xyxy"][gc])
            used = np.zeros(len(gc), bool)
            for r in range(len(pc)):            # pc đã theo conf giảm dần
                row = np.where(used, -1, iou[r])
                j = int(row.argmax())
                if row[j] >= IOU_T:
                    used[j] = True
                    tp[pc[r]] = True
                    gconf[gc[j]] = P["conf"][pc[r]]
    return tp, gconf


# ---------------------------------------------------------------- chỉ số
def ap101(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(trapz(np.interp(x, mrec, mpre), x))


class Scorer:
    """Chuẩn bị sẵn mảng cho một model × một lát cắt để tính nhanh với trọng số ảnh bất kỳ."""

    def __init__(self, P, gt, tp, gconf, level, mask):
        self.level = level
        if level == "ảnh":
            pin, gin = mask[P["img"]], mask[gt["img"]]
        else:
            pin, gin = np.zeros(len(P["img"]), bool), mask
        self.g_img, self.g_cls, self.g_hit = gt["img"][gin], gt["cls"][gin], gconf[gin] >= CONF_T
        self.g_weak = np.isin(self.g_cls, WEAK)
        self.classes = []
        if level == "ảnh":
            p_img, p_cls, p_conf, p_tp = P["img"][pin], P["cls"][pin], P["conf"][pin], tp[pin]
            self.p_img, self.p_hi, self.p_tp_hi = p_img, p_conf >= CONF_T, p_tp & (p_conf >= CONF_T)
            for c in range(len(CLASSES)):
                if c in NO_AP or (self.g_cls == c).sum() < MIN_GT_FOR_AP:
                    continue
                m = p_cls == c
                o = np.argsort(-p_conf[m], kind="stable")
                self.classes.append((c, p_img[m][o], p_tp[m][o], self.g_img[self.g_cls == c]))

    def __call__(self, w):
        r = {}
        gw = w[self.g_img]
        r["recall"] = float((gw * self.g_hit).sum() / max(gw.sum(), 1e-9))
        if self.g_weak.any() and self.level == "ảnh":
            ww = gw[self.g_weak]
            r["recall_lớp_yếu"] = float((ww * self.g_hit[self.g_weak]).sum() / max(ww.sum(), 1e-9))
        if self.level == "ảnh":
            pw = w[self.p_img]
            r["precision"] = float((pw * self.p_tp_hi).sum() / max((pw * self.p_hi).sum(), 1e-9))
            aps = []
            for c, pimg, ptp, gimg in self.classes:
                npos = w[gimg].sum()
                if npos <= 0:
                    continue
                pw = w[pimg]
                ctp, cfp = np.cumsum(pw * ptp), np.cumsum(pw * ~ptp)
                aps.append(ap101(ctp / npos, ctp / np.maximum(ctp + cfp, 1e-9)))
            r["mAP50"] = float(np.mean(aps)) if aps else float("nan")
        return r


def cmd_report(a):
    gt = load_gt(a.set)
    tags = load_tags(gt["names"])
    slices = slice_defs(gt, tags)
    n = len(gt["names"])
    models = {}
    for nm in a.names:
        P = pickle.load(gzip.open(OUT / f"pred_{nm}_{a.set}.pkl.gz", "rb"))
        assert P["names"] == gt["names"], f"{nm}: thứ tự ảnh khác GT"
        tp, gconf = match(P, gt)
        units = [Scorer(P, gt, tp, gconf, lvl, m) for _, lvl, m in slices]
        for c in range(len(CLASSES)):          # thêm "lát cắt theo lớp": chỉ giữ dự đoán và nhãn của lớp c
            pm, gm = P["cls"] == c, gt["cls"] == c
            Pc = {k: P[k][pm] for k in ("img", "cls", "conf", "xyxy")}
            gc_ = {k: gt[k][gm] for k in ("img", "cls", "xyxy", "occ")}
            sc = Scorer(Pc, gc_, tp[pm], gconf[gm], "ảnh", np.ones(n, bool))
            if c in NO_AP:
                sc.classes = []
            sc.classes = [(cc, a_, b_, d_) for cc, a_, b_, d_ in sc.classes]  # AP của chính lớp c
            units.append(sc)
        models[nm] = units
        print(f"đã ghép {nm}")
    rng = np.random.default_rng(a.seed)
    W = [np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64) for _ in range(a.boot)]
    one = np.ones(n)
    slices = slices + [(f"Lớp: {c}", "lớp", gt["cls"] == i) for i, c in enumerate(CLASSES)]
    rows = []
    ref = a.ref or a.names[0]
    t0 = time.time()
    for si, (sname, lvl, mask) in enumerate(slices):
        n_img = int(mask.sum()) if lvl == "ảnh" else ""
        n_obj = int(mask[gt["img"]].sum()) if lvl == "ảnh" else int(mask.sum())
        if lvl == "lớp":
            n_img = int(np.unique(gt["img"][mask]).size)
        point = {nm: models[nm][si](one) for nm in a.names}
        boots = {nm: [models[nm][si](w) for w in W] for nm in a.names}
        for nm in a.names:
            for k, v in point[nm].items():
                b = np.array([x[k] for x in boots[nm]])
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                row = {"set": a.set, "slice": sname, "level": lvl, "n_images": n_img, "n_objects": n_obj,
                       "model": nm, "metric": k, "value": v, "lo": lo, "hi": hi}
                if nm != ref:
                    d = b - np.array([x[k] for x in boots[ref]])
                    row.update(diff_vs_ref=v - point[ref][k], diff_lo=np.nanpercentile(d, 2.5),
                               diff_hi=np.nanpercentile(d, 97.5))
                rows.append(row)
        print(f"  {si + 1}/{len(slices)} {sname} ({time.time() - t0:.0f}s)")
    tag = a.tag or "_".join(a.names)
    f = OUT / f"report_{a.set}_{tag}.csv"
    keys = ["set", "slice", "level", "n_images", "n_objects", "model", "metric", "value", "lo", "hi",
            "diff_vs_ref", "diff_lo", "diff_hi"]
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    # bảng markdown: mỗi lát cắt một dòng, mỗi model một cột (chỉ số chính)
    pct = lambda x: f"{100 * x:.1f}"
    md = [f"# Chấm theo lát cắt · tập {a.set} · tham chiếu {ref}", "",
          f"Khoảng tin cậy 95% bootstrap {a.boot} lần trên ảnh. Đơn vị: điểm %.", ""]
    for metric in ("mAP50", "recall", "recall_lớp_yếu", "precision"):
        md += [f"## {metric}", "", "| Lát cắt | Ảnh | Vật | " + " | ".join(a.names) + " |",
               "|---|---:|---:|" + "---:|" * len(a.names)]
        for sname, lvl, _ in slices:
            cells, meta = [], None
            for nm in a.names:
                r = next((x for x in rows if x["slice"] == sname and x["model"] == nm and x["metric"] == metric), None)
                if r is None:
                    cells.append("")
                    continue
                meta = r
                c = f"{pct(r['value'])} [{pct(r['lo'])}–{pct(r['hi'])}]"
                if "diff_vs_ref" in r:
                    sig = "*" if r["diff_lo"] > 0 or r["diff_hi"] < 0 else ""
                    c += f" ({100 * r['diff_vs_ref']:+.1f}{sig})"
                cells.append(c)
            if meta:
                md.append(f"| {sname} | {meta['n_images']} | {meta['n_objects']} | " + " | ".join(cells) + " |")
        md.append("")
    md.append("(+x*) = chênh so với tham chiếu, * = khoảng tin cậy của chênh lệch không chứa 0.")
    (OUT / f"report_{a.set}_{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Đã lưu {f} và .md")


def cmd_slices(a):
    """Chỉ dựng GT + đếm lát cắt (kiểm tra khớp với Bước 3), không cần GPU."""
    gt = load_gt(a.set)
    for name, lvl, m in slice_defs(gt, load_tags(gt["names"])):
        print(f"{name:40s} {lvl:4s} " + (f"{m.sum()} ảnh" if lvl == "ảnh" else f"{m.sum()} vật"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--weights", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--set", default="test")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--chunk", type=int, default=64)
    r = sub.add_parser("report")
    r.add_argument("--set", default="test")
    r.add_argument("--names", nargs="+", required=True)
    r.add_argument("--ref")
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--tag")
    s = sub.add_parser("slices")
    s.add_argument("--set", default="test")
    a = ap.parse_args()
    {"predict": cmd_predict, "report": cmd_report, "slices": cmd_slices}[a.cmd](a)


if __name__ == "__main__":
    main()
