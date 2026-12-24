"""Gộp test (5.000) + holdout (5.000) thành MỘT tập test = toàn bộ 10.000 ảnh val (góp ý mentor).

Không cần chia lại, không cần train lại:
  1) ghi danh sách ảnh lists/test10k.txt = test.txt + holdout.txt
  2) ghép nhãn thật (gt_test + gt_holdout -> gt_test10k)
  3) với mỗi model: nếu chưa có dự đoán trên holdout thì dự đoán (cần GPU), rồi ghép
     pred_<model>_test + pred_<model>_holdout -> pred_<model>_test10k
  4) chấm lại bằng compare_rounds.py trên test10k, ghi results/so_sanh_test10k_r{1,2,3}.md

Chạy (trên PC, từ thư mục gốc dự án):
  python scripts\\make_test10k.py
  python scripts\\make_test10k.py --skip-compare     # chỉ chuẩn bị dữ liệu và dự đoán
"""
import argparse, gzip, pickle, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import eval_slices as E
import al_round as A

MODELS = ["m0"] + [f"{b}_r{r}" for r in (1, 2, 3) for b in ("random", "targeted", "oracle")]


def weights_of(nm):
    return A.M0 if nm == "m0" else A.RUNS / nm / "weights" / "best.pt"


def load(f):
    return pickle.load(gzip.open(f, "rb"))


def save(obj, f):
    pickle.dump(obj, gzip.open(f, "wb"))


def merge_gt():
    f = E.OUT / "gt_test10k.pkl.gz"
    a, b = E.load_gt("test"), E.load_gt("holdout")
    off = len(a["names"])
    gt = {"names": a["names"] + b["names"],
          "img": np.concatenate([a["img"], b["img"] + off]),
          "cls": np.concatenate([a["cls"], b["cls"]]),
          "xyxy": np.concatenate([a["xyxy"], b["xyxy"]]),
          "occ": np.concatenate([a["occ"], b["occ"]])}
    assert len(set(gt["names"])) == 10000, "test và holdout phải rời nhau và đủ 10.000 ảnh"
    save(gt, f)
    print(f"GT test10k: {len(gt['names'])} ảnh, {len(gt['img'])} vật")
    return off


def merge_pred(nm, off, names10k):
    out = E.OUT / f"pred_{nm}_test10k.pkl.gz"
    if out.exists():
        return
    for s in ("test", "holdout"):
        f = E.OUT / f"pred_{nm}_{s}.pkl.gz"
        if not f.exists():
            w = weights_of(nm)
            assert w.exists(), f"không thấy model {w}"
            print(f"Dự đoán {nm} trên {s} ...")
            E.cmd_predict(argparse.Namespace(weights=str(w), name=nm, set=s,
                                             imgsz=A.CFG["model"]["imgsz"], batch=16, chunk=64))
    a, b = load(E.OUT / f"pred_{nm}_test.pkl.gz"), load(E.OUT / f"pred_{nm}_holdout.pkl.gz")
    P = {k: np.concatenate([a[k], b[k] + (off if k == "img" else 0)]) for k in ("img", "cls", "conf", "xyxy")}
    P["names"] = a["names"] + b["names"]
    P["weights"] = a.get("weights", "")
    assert P["names"] == names10k
    save(P, out)
    print(f"Đã ghép {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--skip-compare", action="store_true")
    a = ap.parse_args()

    lines = [l for s in ("test", "holdout") for l in open(E.LISTS / f"{s}.txt", encoding="utf-8") if l.strip()]
    (E.LISTS / "test10k.txt").write_text("".join(l if l.endswith("\n") else l + "\n" for l in lines),
                                         encoding="utf-8")
    off = merge_gt()
    names10k = load(E.OUT / "gt_test10k.pkl.gz")["names"]
    for nm in a.models:
        merge_pred(nm, off, names10k)
    if a.skip_compare:
        return

    cmp_ = str(Path(__file__).parent / "compare_rounds.py")
    res = E.OUT.parent
    for r in (1, 2, 3):
        ms = ["m0"] + [f"{b}_r{k}" for k in range(1, r + 1) for b in ("random", "targeted", "oracle")]
        pairs = [f"targeted_r{r}:random_r{r}", f"oracle_r{r}:random_r{r}", f"targeted_r{r}:m0"]
        if r > 1:
            pairs.append(f"targeted_r{r}:targeted_r{r - 1}")
        subprocess.run([sys.executable, cmp_, "--set", "test10k", "--models", *ms, "--pairs", *pairs,
                        "--out", str(res / f"so_sanh_test10k_r{r}.md")], check=True)
    # báo cáo đầy đủ của M0 trên test 10k (theo lớp, theo lát cắt, có khoảng tin cậy) -> results/eval/report_test10k_m0.md
    subprocess.run([sys.executable, str(Path(__file__).parent / "eval_slices.py"), "report", "--set", "test10k",
                    "--names", "m0"], check=True)
    print("XONG. Kết quả: results/so_sanh_test10k_r1.md, _r2.md, _r3.md, results/eval/report_test10k_m0.md")


if __name__ == "__main__":
    main()
