"""So sánh nhanh các model sau mỗi vòng: chỉ số chính + khoảng tin cậy bootstrap ghép cặp.
   python scripts/compare_rounds.py --models m0 random_r2 targeted_r2 oracle_r2 --pairs targeted_r2:random_r2 ...
"""
import argparse, gzip, pickle, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import eval_slices as E
from bdd_stream import CLASSES

CLS9 = [c for c in range(10) if c != CLASSES.index("train")]
WEAK, BT, PED = [1, 6, 7], [3, 4], [0]


def prep(nm, gt, set_name):
    P = pickle.load(gzip.open(E.OUT / f"pred_{nm}_{set_name}.pkl.gz", "rb"))
    assert P["names"] == gt["names"]
    tp, gc = E.match(P, gt)
    d = {}
    for c in CLS9:
        m = P["cls"] == c
        o = np.argsort(-P["conf"][m], kind="stable")
        g = gt["cls"] == c
        d[c] = (P["img"][m][o], tp[m][o], gt["img"][g], (gc >= E.CONF_T)[g])
    return d, P, tp, gc


def ap(w, pimg, ptp, gimg):
    npos = w[gimg].sum()
    pw = w[pimg]
    ctp, cfp = np.cumsum(pw * ptp), np.cumsum(pw * ~ptp)
    return E.ap101(ctp / npos, ctp / np.maximum(ctp + cfp, 1e-9))


def metrics(d, w):
    a = {c: ap(w, *d[c][:3]) for c in CLS9}
    rec = lambda cs: sum((w[d[c][2]] * d[c][3]).sum() for c in cs) / sum(w[d[c][2]].sum() for c in cs)
    out = {"mAP50 tổng (9 lớp)": np.mean([a[c] for c in CLS9]),
           "mAP50 lớp yếu (3 lớp)": np.mean([a[c] for c in WEAK]),
           "mAP50 truck+bus": np.mean([a[c] for c in BT]),
           "Recall@0,25 vật lớp yếu": rec(WEAK),
           "Recall@0,25 pedestrian": rec(PED)}
    out.update({f"AP50 {CLASSES[c]}": a[c] for c in [0, 1, 6, 7, 3, 4]})
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--models", nargs="+", required=True)
    ap_.add_argument("--pairs", nargs="+", default=[], help="a:b nghĩa là a − b")
    ap_.add_argument("--set", default="test")
    ap_.add_argument("--boot", type=int, default=300)
    ap_.add_argument("--out")
    a = ap_.parse_args()
    gt = E.load_gt(a.set)
    n = len(gt["names"])
    tags = E.load_tags(gt["names"])
    slices = [s for s in E.slice_defs(gt, tags) if s[1] == "ảnh"]
    D, slice_map = {}, {}
    for nm in a.models:
        d, P, tp, gc = prep(nm, gt, a.set)
        D[nm] = d
        slice_map[nm] = {sn: E.Scorer(P, gt, tp, gc, lvl, m)(np.ones(n))["mAP50"] for sn, lvl, m in slices}
    one = np.ones(n)
    point = {nm: metrics(D[nm], one) for nm in a.models}
    rng = np.random.default_rng(42)
    boots = {nm: [] for nm in a.models}
    t0 = time.time()
    for _ in range(a.boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for nm in a.models:
            boots[nm].append(metrics(D[nm], w))
    lines = [f"# So sánh · tập {a.set} · bootstrap ghép cặp {a.boot} lần", "",
             "| Chỉ số | " + " | ".join(a.models) + " | " + " | ".join(p.replace(":", " − ") for p in a.pairs) + " |",
             "|---|" + "---:|" * (len(a.models) + len(a.pairs))]
    for k in point[a.models[0]]:
        cells = [f"{100 * point[nm][k]:.1f}" for nm in a.models]
        for p in a.pairs:
            x, y = p.split(":")
            dd = np.array([b[k] for b in boots[x]]) - np.array([b[k] for b in boots[y]])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            cells.append(f"{100 * (point[x][k] - point[y][k]):+.1f} [{100 * lo:+.1f}; {100 * hi:+.1f}]"
                         + ("*" if lo > 0 or hi < 0 else ""))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "## mAP50 theo lát cắt (ảnh)", "", "| Lát cắt | " + " | ".join(a.models) + " |",
              "|---|" + "---:|" * len(a.models)]
    for sn, _, _ in slices:
        lines.append(f"| {sn} | " + " | ".join(f"{100 * slice_map[nm][sn]:.1f}" for nm in a.models) + " |")
    lines.append("\n* = khoảng tin cậy 95% của chênh lệch không chứa 0.")
    txt = "\n".join(lines) + "\n"
    print(txt)
    print(f"bootstrap {time.time() - t0:.0f}s")
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
