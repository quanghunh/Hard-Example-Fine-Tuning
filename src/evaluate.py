"""Chấm model: dự đoán một tập, ghép với nhãn, tính mAP50 / recall / precision theo lát cắt và theo lớp,
khoảng tin cậy 95% bằng bootstrap ghép cặp trên ảnh. Cách chấm giữ nguyên từ đợt trước.

Dùng trong notebook:
  predict(ctx, weights, "m0", "test")
  report(ctx, "val", ["m0", "m1_r3", "m2_r3"], ref="m0")
"""
import sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CFG, CLASSES, NO_AP, iou_mat, save_pkl, load_pkl, read_list, abs_path, profile, pct

WEAK = [CLASSES.index(c) for c in ("rider", "motorcycle", "bicycle")]
BIG = [CLASSES.index(c) for c in ("truck", "bus")]
IOU_T, CONF_T, MIN_GT_FOR_AP = CFG["eval"]["match_iou"], CFG["eval"]["conf"], 10
trapz = getattr(np, "trapezoid", None) or np.trapz


def pred_file(ctx, name, set_name):
    return ctx.evald / f"pred_{name}_{set_name}.pkl.gz"


def predict(ctx, weights, name, set_name, batch=16, chunk=64, force=False):
    f = pred_file(ctx, name, set_name)
    if f.exists() and not force:
        return load_pkl(f)
    from ultralytics import YOLO
    model = YOLO(str(weights))
    lines = read_list(ctx.list_file(set_name))
    paths = [abs_path(l) for l in lines]
    P = {"img": [], "cls": [], "conf": [], "xyxy": []}
    t0 = time.time()
    for s in range(0, len(paths), chunk):
        res = model.predict(paths[s:s + chunk], imgsz=CFG["model"]["imgsz"], conf=0.001, iou=0.7, max_det=300,
                            half=True, batch=batch, verbose=False)
        for k, r in enumerate(res):
            b = r.boxes
            P["img"].append(np.full(len(b), s + k, np.int32))
            P["cls"].append(b.cls.cpu().numpy().astype(np.int16))
            P["conf"].append(b.conf.cpu().numpy().astype(np.float32))
            P["xyxy"].append(b.xyxy.cpu().numpy().astype(np.float32))
        done = min(s + chunk, len(paths))
        print(f"\r  dự đoán {name} trên {set_name}: {done}/{len(paths)} · {done / (time.time() - t0):.0f} ảnh/s",
              end="", flush=True)
    print()
    P = {k: np.concatenate(v) for k, v in P.items()}
    P["names"] = ctx.names(set_name)
    P["weights"] = str(weights)
    save_pkl(P, f)
    return P


def match(P, gt, conf_min=0.0):
    """Ghép tham lam theo conf giảm dần (cùng lớp, IoU ≥ 0,5).
    -> tp (mỗi dự đoán), gconf (conf của dự đoán khớp với mỗi vật, -1 nếu sót)."""
    tp = np.zeros(len(P["img"]), bool)
    gconf = np.full(len(gt["img"]), -1.0, np.float32)
    po = np.lexsort((-P["conf"], P["img"]))
    po = po[P["conf"][po] >= conf_min]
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
            for r in range(len(pc)):
                row = np.where(used, -1, iou[r])
                j = int(row.argmax())
                if row[j] >= IOU_T:
                    used[j] = True
                    tp[pc[r]] = True
                    gconf[gc[j]] = P["conf"][pc[r]]
    return tp, gconf


def ap101(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(trapz(np.interp(x, mrec, mpre), x))


def sizes(gt):
    return np.sqrt((gt["xyxy"][:, 2] - gt["xyxy"][:, 0]) * (gt["xyxy"][:, 3] - gt["xyxy"][:, 1]))


def slice_defs(gt):
    tags = profile()
    rows = [tags[n] for n in gt["names"]]
    n = len(gt["names"])
    size = sizes(gt)
    nb = np.bincount(gt["img"], minlength=n)
    nsmall = np.bincount(gt["img"], weights=size < 32, minlength=n)
    has = lambda cs: np.bincount(gt["img"], weights=np.isin(gt["cls"], cs), minlength=n) > 0
    tod = np.array([r["timeofday"] for r in rows])
    wx = np.array([r["weather"] for r in rows])
    scene = np.array([r["scene"] for r in rows])
    C = CLASSES.index
    return [
        ("Tổng thể", "ảnh", np.ones(n, bool)),
        ("Vật nhỏ (<32 px)", "vật", size < 32),
        ("Vật rất nhỏ (<16 px)", "vật", size < 16),
        ("Vật bị che", "vật", gt["occ"]),
        ("Vật lớp yếu (rider/xe máy/xe đạp)", "vật", np.isin(gt["cls"], WEAK)),
        ("Vật truck/bus", "vật", np.isin(gt["cls"], BIG)),
        ("Ảnh nhiều vật nhỏ (≥60% vật <32 px)", "ảnh", nsmall >= 0.6 * np.maximum(nb, 1)),
        ("Ảnh đông (>25 vật)", "ảnh", nb > 25),
        ("Ảnh thưa (≤10 vật)", "ảnh", nb <= 10),
        ("Có lớp yếu (rider/xe máy/xe đạp)", "ảnh", has(WEAK)),
        ("Có xe máy", "ảnh", has([C("motorcycle")])),
        ("Có bus", "ảnh", has([C("bus")])),
        ("Đêm", "ảnh", tod == "night"),
        ("Bình minh/hoàng hôn", "ảnh", tod == "dawn/dusk"),
        ("Thời tiết xấu (mưa/tuyết/sương)", "ảnh", np.isin(wx, ["rainy", "snowy", "foggy"])),
        ("Cao tốc", "ảnh", scene == "highway"),
    ]


class Scorer:
    def __init__(self, P, gt, tp, gconf, level, mask, classes=None):
        self.level = level
        if level == "ảnh":
            pin, gin = mask[P["img"]], mask[gt["img"]]
        else:
            pin, gin = np.zeros(len(P["img"]), bool), mask
        self.g_img, self.g_cls, self.g_hit = gt["img"][gin], gt["cls"][gin], gconf[gin] >= CONF_T
        self.classes = []
        if level == "ảnh":
            p_img, p_cls, p_conf, p_tp = P["img"][pin], P["cls"][pin], P["conf"][pin], tp[pin]
            self.p_img, self.p_hi, self.p_tp_hi = p_img, p_conf >= CONF_T, p_tp & (p_conf >= CONF_T)
            for c in (classes if classes is not None else range(len(CLASSES))):
                if c in NO_AP or (self.g_cls == c).sum() < MIN_GT_FOR_AP:
                    continue
                m = p_cls == c
                o = np.argsort(-p_conf[m], kind="stable")
                self.classes.append((c, p_img[m][o], p_tp[m][o], self.g_img[self.g_cls == c]))

    def __call__(self, w):
        r = {}
        gw = w[self.g_img]
        r["recall"] = float((gw * self.g_hit).sum() / max(gw.sum(), 1e-9))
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


def units_for(P, gt):
    tp, gconf = match(P, gt)
    n = len(gt["names"])
    slices = slice_defs(gt)
    units = [(nm, lvl, Scorer(P, gt, tp, gconf, lvl, m)) for nm, lvl, m in slices]
    units.append(("mAP50 lớp yếu", "ảnh", Scorer(P, gt, tp, gconf, "ảnh", np.ones(n, bool), WEAK)))
    units.append(("mAP50 truck+bus", "ảnh", Scorer(P, gt, tp, gconf, "ảnh", np.ones(n, bool), BIG)))
    from common import CFG as _C
    for g, cs in _C["errors"]["groups"].items():      # theo nhóm lớp điểm yếu (để đo đúng nhóm được nhắm)
        ids = [CLASSES.index(c) for c in cs]
        units.append((f"Nhóm {g}: mAP50", "ảnh", Scorer(P, gt, tp, gconf, "ảnh", np.ones(n, bool), ids)))
        units.append((f"Nhóm {g}: vật", "vật", Scorer(P, gt, tp, gconf, "vật", np.isin(gt["cls"], ids))))
    for c, cname in enumerate(CLASSES):
        if c in NO_AP:
            continue
        pm, gm = P["cls"] == c, gt["cls"] == c
        Pc = {k: P[k][pm] for k in ("img", "cls", "conf", "xyxy")}
        Gc = {k: gt[k][gm] for k in ("img", "cls", "xyxy", "occ")}
        Gc["names"] = gt["names"]
        units.append((f"Lớp: {cname}", "ảnh", Scorer(Pc, Gc, tp[pm], gconf[gm], "ảnh", np.ones(n, bool), [c])))
    return units


def report(ctx, set_name, names, ref=None, boot=None, tag=None, seed=42):
    """Bảng so sánh nhiều model trên một tập. Trả về dict kết quả và ghi file .md."""
    gt = ctx.gt(set_name)
    n = len(gt["names"])
    boot = boot or CFG["eval"]["bootstrap"]
    ref = ref or names[0]
    models = {}
    for nm in names:
        P = load_pkl(pred_file(ctx, nm, set_name))
        assert P["names"] == gt["names"], f"{nm}: thứ tự ảnh khác nhãn"
        models[nm] = units_for(P, gt)
    rng = np.random.default_rng(seed)
    Wb = [np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64) for _ in range(boot)]
    one = np.ones(n)
    res = {}
    for ui in range(len(models[ref])):
        uname, lvl, _ = models[ref][ui]
        point = {nm: models[nm][ui][2](one) for nm in names}
        boots = {nm: [models[nm][ui][2](w) for w in Wb] for nm in names}
        for nm in names:
            for k, v in point[nm].items():
                b = np.array([x[k] for x in boots[nm]])
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                row = {"value": v, "lo": lo, "hi": hi}
                if nm != ref:
                    d = b - np.array([x[k] for x in boots[ref]])
                    row.update(diff=v - point[ref][k], dlo=np.nanpercentile(d, 2.5), dhi=np.nanpercentile(d, 97.5))
                res[(uname, nm, k)] = row
    tag = tag or "_".join(names)
    md = [f"# Chấm trên tập {set_name} ({ctx.label}, {n} ảnh, {len(gt['img'])} vật) · tham chiếu {ref}", "",
          f"Khoảng tin cậy 95% bootstrap {boot} lần trên ảnh. Đơn vị: điểm %. (±x*) = chênh so với {ref}, "
          "* = khoảng tin cậy của chênh lệch không chứa 0.", ""]
    for metric in ("mAP50", "recall", "precision"):
        md += [f"## {metric}", "", "| Lát cắt | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for uname, lvl, _ in models[ref]:
            if metric != "mAP50" and (uname.startswith("mAP50 ") or uname.endswith(": mAP50")):   # chỉ có nghĩa với mAP50 (trước lặp số tổng)
                continue
            cells = []
            for nm in names:
                r = res.get((uname, nm, metric))
                if r is None:
                    cells.append("")
                    continue
                c = f"{pct(r['value'])} [{pct(r['lo'])}–{pct(r['hi'])}]"
                if "diff" in r and not np.isnan(r["diff"]):
                    sig = "*" if r["dlo"] > 0 or r["dhi"] < 0 else ""
                    c += f" ({100 * r['diff']:+.1f}{sig})"
                cells.append(c)
            if any(cells):
                md.append(f"| {uname} | " + " | ".join(cells) + " |")
        md.append("")
    f = ctx.out / f"cham_{set_name}_{tag}.md"
    f.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Đã ghi {f}")
    return res


def point(ctx, set_name, names):
    """Chỉ số điểm (không bootstrap) cho nhiều model: dict[(unit, model, metric)] -> giá trị. Dùng cho phiếu phân tích."""
    gt = ctx.gt(set_name)
    one = np.ones(len(gt["names"]))
    out = {}
    for nm in names:
        P = load_pkl(pred_file(ctx, nm, set_name))
        for uname, lvl, sc in units_for(P, gt):
            for k, v in sc(one).items():
                out[(uname, nm, k)] = v
    return out
