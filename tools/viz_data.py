"""Vẽ ảnh minh họa từ dữ liệu BDD100K thật cho báo cáo và trang demo.

Cần data/prepared và file dự đoán trong results/chinh-thuc/eval (không có trong git).
Chạy:  python tools/viz_data.py [phan]
phan: da_dang | loi | m0_m2 | chon | tat_ca (mặc định)
Đầu ra: docs/bao-cao/img/du_lieu/*.jpg
"""
import gzip, pickle, sys, csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data/prepared"
EV = ROOT / "results/chinh-thuc/eval"
OUT = ROOT / "docs/bao-cao/img/du_lieu"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
VI = {"pedestrian": "người đi bộ", "rider": "người lái xe", "car": "ô tô", "truck": "xe tải", "bus": "xe buýt",
      "train": "tàu", "motorcycle": "xe máy", "bicycle": "xe đạp", "traffic light": "đèn GT", "traffic sign": "biển báo"}
COL = {0: (231, 76, 60), 1: (155, 89, 182), 2: (37, 125, 224), 3: (244, 114, 48), 4: (241, 196, 15), 5: (120, 120, 120),
       6: (46, 158, 91), 7: (26, 188, 156), 8: (236, 64, 122), 9: (0, 172, 193)}
FD = "/usr/share/fonts/truetype/dejavu/"
def font(sz, bold=False):
    try:
        return ImageFont.truetype(FD + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), sz)
    except OSError:
        return ImageFont.load_default()

def load(p):
    return pickle.load(gzip.open(p))

TAGS = {r["image"]: r for r in csv.DictReader(open(DS / "meta/profile.csv", encoding="utf-8"))}
def img_path(name, split):
    r = TAGS[name]
    return DS / "images" / r["split"] / r["subdir"] / name

def iou(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1]); x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)

def box(d, xy, c, w=3, label=None, fs=16, dashed=False, below=False):
    x1, y1, x2, y2 = [float(v) for v in xy]
    if dashed:
        L = 10
        for (a, b, cc, dd) in [(x1, y1, x2, y1), (x1, y2, x2, y2), (x1, y1, x1, y2), (x2, y1, x2, y2)]:
            n = int(max(abs(cc - a), abs(dd - b)) // L) + 1
            for k in range(0, n, 2):
                t0, t1 = k / n, min((k + 1) / n, 1)
                d.line([(a + (cc - a) * t0, b + (dd - b) * t0), (a + (cc - a) * t1, b + (dd - b) * t1)], fill=c, width=w)
    else:
        d.rectangle([x1, y1, x2, y2], outline=c, width=w)
    if label:
        f = font(fs, True)
        tw = d.textlength(label, font=f)
        ty = (y2 + 2) if below else (y1 - fs - 6 if y1 > fs + 8 else y2 + 2)
        d.rectangle([x1, ty, x1 + tw + 8, ty + fs + 5], fill=c)
        d.text((x1 + 4, ty + 1), label, fill=(255, 255, 255), font=f)

def caption(im, text, sub=None, h=None):
    fs = max(18, im.width // 34)
    h = h or (fs * 2 + 14 if sub else fs + 16)
    out = Image.new("RGB", (im.width, im.height + h), (255, 255, 255))
    out.paste(im, (0, h))
    d = ImageDraw.Draw(out)
    d.text((10, 6), text, fill=(31, 31, 31), font=font(fs, True))
    if sub:
        d.text((10, 10 + fs), sub, fill=(100, 100, 100), font=font(int(fs * 0.8)))
    return out

def grid(ims, cols, pad=12, bg=(255, 255, 255)):
    w = max(i.width for i in ims); h = max(i.height for i in ims)
    rows = (len(ims) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), bg)
    for k, im in enumerate(ims):
        out.paste(im, (pad + (k % cols) * (w + pad), pad + (k // cols) * (h + pad)))
    return out

def legend_bar(width, items, fs=18):
    out = Image.new("RGB", (width, fs + 20), (255, 255, 255)); d = ImageDraw.Draw(out); x = 12
    for c, t in items:
        d.rectangle([x, 8, x + fs, 8 + fs], fill=c); x += fs + 6
        d.text((x, 6), t, fill=(60, 60, 60), font=font(fs)); x += d.textlength(t, font=font(fs)) + 22
    return out

TOD = {"daytime": "Ngày", "night": "Đêm", "dawn/dusk": "Bình minh/hoàng hôn"}
WX = {"clear": "trời quang", "partly cloudy": "ít mây", "overcast": "u ám", "rainy": "mưa", "snowy": "tuyết", "foggy": "sương mù", "undefined": "không rõ"}

# ---------------------------------------------------------------- 1. dữ liệu đa dạng
def da_dang():
    gt = load(DS / "meta/gt_val.pkl.gz"); names = gt["names"]
    nb = np.bincount(gt["img"], minlength=len(names))
    want = [("daytime", ("clear",), lambda n: n > 30, "Ngày · trời quang · đường đông"),
            ("night", ("clear",), lambda n: 12 <= n <= 25, "Đêm · đường vừa"),
            ("daytime", ("rainy",), lambda n: 10 <= n <= 30, "Ngày · trời mưa"),
            ("dawn/dusk", ("clear", "partly cloudy"), lambda n: 10 <= n <= 30, "Bình minh / hoàng hôn"),
            ("night", ("rainy", "snowy"), lambda n: 8 <= n <= 30, "Đêm · mưa/tuyết"),
            ("daytime", ("snowy", "overcast"), lambda n: n <= 10, "Ngày · tuyết/u ám · đường thưa")]
    rng = np.random.default_rng(7); ims = []
    for tod, wxs, cond, title in want:
        cand = [i for i, n in enumerate(names) if TAGS[n]["timeofday"] == tod and TAGS[n]["weather"] in wxs and cond(nb[i])]
        i = int(rng.choice(cand)); n = names[i]
        im = Image.open(img_path(n, "val")).convert("RGB"); d = ImageDraw.Draw(im)
        for g in np.where(gt["img"] == i)[0]:
            box(d, gt["xyxy"][g], COL[int(gt["cls"][g])], 3)
        im = im.resize((640, 360))
        ims.append(caption(im, title, f"{nb[i]} vật được gán nhãn"))
    g = grid(ims, 3)
    leg = legend_bar(g.width, [(COL[c], VI[CLASSES[c]]) for c in (0, 1, 2, 3, 4, 6, 7, 8, 9)])
    out = Image.new("RGB", (g.width, g.height + leg.height), "white"); out.paste(leg, (0, 0)); out.paste(g, (0, leg.height))
    out.save(OUT / "du_lieu_da_dang.jpg", quality=85)

# ---------------------------------------------------------------- 2. tám loại lỗi
def match(P, gt, conf=0.25):
    tp = np.zeros(len(P["img"]), bool); gm = np.full(len(gt["img"]), -1)
    for i in range(len(gt["names"])):
        pi = np.where((P["img"] == i) & (P["conf"] >= conf))[0]; pi = pi[np.argsort(-P["conf"][pi])]
        gi = np.where(gt["img"] == i)[0]
        used = set()
        for p in pi:
            cand = [g for g in gi if gt["cls"][g] == P["cls"][p] and g not in used]
            if not cand: continue
            io = iou(P["xyxy"][p], gt["xyxy"][cand]); k = int(np.argmax(io))
            if io[k] >= 0.5:
                tp[p] = True; gm[cand[k]] = p; used.add(cand[k])
    return tp, gm

def classify_full(P, gt):
    tp, gm = match(P, gt)
    size = np.sqrt((gt["xyxy"][:, 2] - gt["xyxy"][:, 0]) * (gt["xyxy"][:, 3] - gt["xyxy"][:, 1]))
    hard = np.array([TAGS[n]["timeofday"] == "night" or TAGS[n]["weather"] in ("rainy", "snowy", "foggy") for n in gt["names"]])
    hi = P["conf"] >= 0.25; out = []; expl = np.zeros(len(P["img"]), bool)
    for g in np.where(gm < 0)[0]:
        c = int(gt["cls"][g])
        if c == 5: continue
        im = gt["img"][g]; pi = np.where((P["img"] == im) & hi)[0]; t, pj = None, None
        if len(pi):
            io = iou(gt["xyxy"][g], P["xyxy"][pi])
            oth = (P["cls"][pi] != c) & (io >= .5); loose = (P["cls"][pi] == c) & (io >= .1) & (io < .5)
            if oth.any(): t, pj = "L1", pi[oth][np.argmax(io[oth])]
            elif loose.any(): t, pj = "L2", pi[loose][np.argmax(io[loose])]
            if pj is not None: expl[pj] = True
        if t is None:
            t = "L3" if size[g] < 16 else "L4" if size[g] < 32 else "L5" if (gt["occ"][g] or gt["trunc"][g]) else "L6" if hard[im] else "L7"
        out.append((t, int(g), None if pj is None else int(pj), size[g]))
    for p in np.where(hi & ~tp & ~expl)[0]:
        if int(P["cls"][p]) != 5: out.append(("L8", None, int(p), 0))
    return out, tp, gm

TITLES = {"L1": "L1 · Nhận nhầm lớp", "L2": "L2 · Hộp lệch", "L3": "L3 · Sót vật rất nhỏ (<16 px)", "L4": "L4 · Sót vật nhỏ (16–32 px)",
          "L5": "L5 · Sót vật bị che / cắt mép", "L6": "L6 · Sót do đêm / trời xấu", "L7": "L7 · Sót vật rõ (thiếu dữ liệu)", "L8": "L8 · Báo vật không có"}
GREEN, RED = (46, 158, 91), (231, 76, 60)

def crop_show(name, gt_box, gt_cls, pred_box, pred_cls, pred_conf, t, ctx=3.0, minsz=220):
    im = Image.open(img_path(name, "val")).convert("RGB")
    ref = gt_box if gt_box is not None else pred_box
    cx, cy = (ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2
    s = max(minsz, max(ref[2] - ref[0], ref[3] - ref[1]) * ctx)
    W, H = s * 16 / 9, s
    x1 = int(np.clip(cx - W / 2, 0, 1280 - W)); y1 = int(np.clip(cy - H / 2, 0, 720 - H))
    cr = im.crop((x1, y1, int(x1 + W), int(y1 + H))); sc = 560 / cr.width
    cr = cr.resize((560, 315)); d = ImageDraw.Draw(cr)
    tr = lambda b: [(b[0] - x1) * sc, (b[1] - y1) * sc, (b[2] - x1) * sc, (b[3] - y1) * sc]
    if gt_box is not None:
        box(d, tr(gt_box), GREEN, 3, f"thật: {VI[CLASSES[gt_cls]]}", 14, below=pred_box is not None)
    if pred_box is not None:
        box(d, tr(pred_box), RED, 3, f"model: {VI[CLASSES[pred_cls]]} {pred_conf:.2f}", 14, dashed=True)
    sub = {"L1": f"{VI[CLASSES[gt_cls]] if gt_cls is not None else ''} bị gọi thành {VI[CLASSES[pred_cls]] if pred_cls is not None else ''}",
           "L2": "Có hộp đúng lớp nhưng lệch nhiều so với vật",
           "L3": "Vật quá nhỏ, model không thấy", "L4": "Vật nhỏ ở xa, model bỏ sót",
           "L5": "Vật bị vật khác che hoặc bị cắt mép ảnh", "L6": "Vật đủ to nhưng ảnh đêm / trời xấu",
           "L7": "Vật to, rõ, ban ngày mà vẫn bị sót", "L8": "Model báo một vật không hề có"}[t]
    return caption(cr, TITLES[t], sub)

def loi():
    gt = load(DS / "meta/gt_val.pkl.gz"); P = load(EV / "pred_m0_val.pkl.gz")
    errs, _, _ = classify_full(P, gt)
    pick = {}
    pref = {"L1": lambda g, p, s: gt["cls"][g] in (3, 4) and s > 70, "L2": lambda g, p, s: gt["cls"][g] == 2 and s > 60,
            "L3": lambda g, p, s: gt["cls"][g] in (8, 9) and s > 10, "L4": lambda g, p, s: gt["cls"][g] == 0 and s > 24,
            "L5": lambda g, p, s: gt["cls"][g] in (2, 3, 4) and s > 70, "L6": lambda g, p, s: gt["cls"][g] in (0, 2, 6) and s > 45,
            "L7": lambda g, p, s: s > 45 and gt["cls"][g] in (0, 1, 3, 4, 6, 7), "L8": lambda g, p, s: P["conf"][p] > 0.6 and (P["xyxy"][p][2] - P["xyxy"][p][0]) > 50}
    rng = np.random.default_rng(3)
    for t in TITLES:
        cand = [e for e in errs if e[0] == t and pref[t](e[1], e[2], e[3])] or [e for e in errs if e[0] == t]
        pick[t] = cand[int(rng.integers(len(cand)))]
    ims = []
    for t in TITLES:
        _, g, p, _ = pick[t]
        name = gt["names"][gt["img"][g] if g is not None else P["img"][p]]
        ims.append(crop_show(name, gt["xyxy"][g] if g is not None else None, int(gt["cls"][g]) if g is not None else None,
                             P["xyxy"][p] if p is not None else None, int(P["cls"][p]) if p is not None else None,
                             float(P["conf"][p]) if p is not None else 0, t, minsz=140 if t in ("L3", "L4") else 220))
    g = grid(ims, 4)
    leg = legend_bar(g.width, [(GREEN, "khung thật (nhãn)"), (RED, "khung model dự đoán (nét đứt)")])
    out = Image.new("RGB", (g.width, g.height + leg.height), "white"); out.paste(leg, (0, 0)); out.paste(g, (0, leg.height))
    out.save(OUT / "tam_loai_loi_minh_hoa.jpg", quality=85)

# ---------------------------------------------------------------- 3. M0 vs M2
def draw_eval(name, gi, P, pidx, tp, gm, title):
    im = Image.open(img_path(name, "val")).convert("RGB"); d = ImageDraw.Draw(im)
    found = 0
    for g in gi:
        if gm[g] >= 0:
            box(d, P["xyxy"][gm[g]], GREEN, 3); found += 1
        else:
            box(d, gt_glob["xyxy"][g], RED, 3, dashed=True)
    fp = [p for p in pidx if not tp[p]]
    for p in fp:
        box(d, P["xyxy"][p], (241, 196, 15), 2)
    im = im.resize((800, 450))
    return caption(im, title, f"tìm đúng {found}/{len(gi)} vật · sót {len(gi) - found} · báo nhầm {len(fp)}"), found, len(fp)

def m0_m2():
    global gt_glob
    gt = load(DS / "meta/gt_val.pkl.gz"); gt_glob = gt
    P0 = load(EV / "pred_m0_val.pkl.gz"); P2 = load(EV / "pred_m2_r3_val.pkl.gz")
    t0, g0 = match(P0, gt); t2, g2 = match(P2, gt)
    n = len(gt["names"]); res = []
    for i in range(n):
        gi = np.where(gt["img"] == i)[0]
        if not (10 <= len(gi) <= 30): continue
        f0 = (g0[gi] >= 0).sum(); f2 = (g2[gi] >= 0).sum()
        fp0 = ((P0["img"] == i) & (P0["conf"] >= .25) & ~t0).sum(); fp2 = ((P2["img"] == i) & (P2["conf"] >= .25) & ~t2).sum()
        res.append((f2 - f0 - 0.5 * max(0, fp2 - fp0), i))
    res.sort(reverse=True)
    rows = []
    for _, i in res[:2]:
        gi = np.where(gt["img"] == i)[0]; name = gt["names"][i]
        a, _, _ = draw_eval(name, gi, P0, np.where((P0["img"] == i) & (P0["conf"] >= .25))[0], t0, g0, "Model gốc M0")
        b, _, _ = draw_eval(name, gi, P2, np.where((P2["img"] == i) & (P2["conf"] >= .25))[0], t2, g2, "Sau 3 vòng (phương pháp đề xuất)")
        rows += [a, b]
    g = grid(rows, 2)
    leg = legend_bar(g.width, [(GREEN, "tìm đúng"), (RED, "vật bị sót (nét đứt)"), ((241, 196, 15), "báo nhầm")])
    out = Image.new("RGB", (g.width, g.height + leg.height), "white"); out.paste(leg, (0, 0)); out.paste(g, (0, leg.height))
    out.save(OUT / "m0_vs_m2.jpg", quality=85)

# ---------------------------------------------------------------- 4. ảnh được chọn
def chon():
    gp = load(DS / "pool_labels_hidden/gt_pool.pkl.gz"); idx = {n: i for i, n in enumerate(gp["names"])}
    ims = []
    for r, title, cls_show in [(1, "Vòng 1 · ảnh chọn cho \"xe tải/buýt bị nhầm lớp\"", (3, 4)), (3, "Vòng 3 · ảnh chọn cho \"người đi bộ nhỏ ở xa\"", (0,))]:
        lines = open(ROOT / f"results/chinh-thuc/vong/m2/r{r}/selected.txt").read().split()
        part = [Path(l).name for l in lines[:300]]
        sc = []
        for n in part:
            i = idx[n]; gi = np.where(gp["img"] == i)[0]
            sz = np.sqrt((gp["xyxy"][gi, 2] - gp["xyxy"][gi, 0]) * (gp["xyxy"][gi, 3] - gp["xyxy"][gi, 1]))
            m = np.isin(gp["cls"][gi], cls_show)
            if cls_show == (0,): m &= (sz >= 16) & (sz < 32)
            sc.append((m.sum(), n))
        sc.sort(reverse=True)
        for k, (cnt, n) in enumerate(sc[1:4]):
            i = idx[n]; gi = np.where(gp["img"] == i)[0]
            im = Image.open(img_path(n, "train")).convert("RGB"); d = ImageDraw.Draw(im)
            for g in gi:
                if gp["cls"][g] in cls_show:
                    box(d, gp["xyxy"][g], COL[int(gp["cls"][g])], 4)
            im = im.resize((560, 315))
            what = "xe tải/buýt" if cls_show != (0,) else "người đi bộ nhỏ"
            ims.append(caption(im, title if k == 0 else " ", f"ảnh {k + 1}: {cnt} {what} (đếm sau khi mở nhãn)"))
    grid(ims, 3).save(OUT / "anh_duoc_chon.jpg", quality=85)

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "tat_ca"
    for k, f in [("da_dang", da_dang), ("loi", loi), ("m0_m2", m0_m2), ("chon", chon)]:
        if what in (k, "tat_ca"):
            f(); print("ok", k)
