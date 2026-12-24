import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import viz_data as V

OUT = V.ROOT / "web/img"; OUT.mkdir(parents=True, exist_ok=True)

def save(im, name, w=None):
    if w: im = im.resize((w, int(im.height * w / im.width)))
    im.save(OUT / name, quality=82)

gt = V.load(V.DS / "meta/gt_val.pkl.gz"); V.gt_glob = gt
P0 = V.load(V.EV / "pred_m0_val.pkl.gz"); P2 = V.load(V.EV / "pred_m2_r3_val.pkl.gz")
t0, g0 = V.match(P0, gt); t2, g2 = V.match(P2, gt)

def plain(name, gi, P, tp, gm, i):
    im = Image.open(V.img_path(name, "val")).convert("RGB"); d = ImageDraw.Draw(im)
    for g in gi:
        if gm[g] >= 0: V.box(d, P["xyxy"][gm[g]], V.GREEN, 4)
        else: V.box(d, gt["xyxy"][g], V.RED, 4, dashed=True)
    fp = [p for p in np.where((P["img"] == i) & (P["conf"] >= .25))[0] if not tp[p]]
    for p in fp: V.box(d, P["xyxy"][p], (241, 196, 15), 3)
    return im, int((gm[gi] >= 0).sum()), len(fp)

res = []
for i in range(len(gt["names"])):
    gi = np.where(gt["img"] == i)[0]
    if not (10 <= len(gi) <= 30): continue
    f0 = (g0[gi] >= 0).sum(); f2 = (g2[gi] >= 0).sum()
    fp0 = ((P0["img"] == i) & (P0["conf"] >= .25) & ~t0).sum(); fp2 = ((P2["img"] == i) & (P2["conf"] >= .25) & ~t2).sum()
    res.append((f2 - f0 - 0.5 * max(0, fp2 - fp0), i))
res.sort(reverse=True)
meta = []
for k, (_, i) in enumerate(res[:3]):
    gi = np.where(gt["img"] == i)[0]; n = gt["names"][i]
    a, fa, pa = plain(n, gi, P0, t0, g0, i); b, fb, pb = plain(n, gi, P2, t2, g2, i)
    save(a, f"ss{k}_m0.jpg", 960); save(b, f"ss{k}_m2.jpg", 960)
    meta.append((k, len(gi), fa, pa, fb, pb, V.TAGS[n]["timeofday"], V.TAGS[n]["weather"]))
print("SS", meta)

errs, _, _ = V.classify_full(P0, gt)
pref = {"L1": lambda g, p, s: gt["cls"][g] in (3, 4) and s > 70, "L2": lambda g, p, s: gt["cls"][g] == 2 and s > 60,
        "L3": lambda g, p, s: gt["cls"][g] in (8, 9) and s > 10, "L4": lambda g, p, s: gt["cls"][g] == 0 and s > 24,
        "L5": lambda g, p, s: gt["cls"][g] in (2, 3, 4) and s > 70, "L6": lambda g, p, s: gt["cls"][g] in (0, 2, 6) and s > 45,
        "L7": lambda g, p, s: s > 45 and gt["cls"][g] in (0, 1, 3, 4, 6, 7), "L8": lambda g, p, s: P0["conf"][p] > 0.6 and (P0["xyxy"][p][2] - P0["xyxy"][p][0]) > 50}
rng = np.random.default_rng(3)
for t in V.TITLES:
    cand = [e for e in errs if e[0] == t and pref[t](e[1], e[2], e[3])] or [e for e in errs if e[0] == t]
    _, g, p, _ = cand[int(rng.integers(len(cand)))]
    name = gt["names"][gt["img"][g] if g is not None else P0["img"][p]]
    im = V.crop_show(name, gt["xyxy"][g] if g is not None else None, int(gt["cls"][g]) if g is not None else None,
                     P0["xyxy"][p] if p is not None else None, int(P0["cls"][p]) if p is not None else None,
                     float(P0["conf"][p]) if p is not None else 0, t, minsz=140 if t in ("L3", "L4") else 220)
    hcap = im.height - 315
    save(im.crop((0, hcap, im.width, im.height)), f"loi_{t}.jpg")

names = gt["names"]; nb = np.bincount(gt["img"], minlength=len(names))
want = [("daytime", ("clear",), lambda n: n > 30), ("night", ("clear",), lambda n: 12 <= n <= 25), ("daytime", ("rainy",), lambda n: 10 <= n <= 30),
        ("dawn/dusk", ("clear", "partly cloudy"), lambda n: 10 <= n <= 30), ("night", ("rainy", "snowy"), lambda n: 8 <= n <= 30), ("daytime", ("snowy", "overcast"), lambda n: n <= 10)]
rng = np.random.default_rng(7)
for k, (tod, wxs, cond) in enumerate(want):
    cand = [i for i, n in enumerate(names) if V.TAGS[n]["timeofday"] == tod and V.TAGS[n]["weather"] in wxs and cond(nb[i])]
    i = int(rng.choice(cand)); im = Image.open(V.img_path(names[i], "val")).convert("RGB"); d = ImageDraw.Draw(im)
    for g in np.where(gt["img"] == i)[0]: V.box(d, gt["xyxy"][g], V.COL[int(gt["cls"][g])], 3)
    save(im, f"dl{k}.jpg", 640)
print("ok web")
