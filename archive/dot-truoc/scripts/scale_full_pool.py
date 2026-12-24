"""Công thức chọn ảnh có còn hiệu quả khi dữ liệu lớn hơn không? (thay cho Bước 9 cũ)

Lặp lại đúng VÒNG 1 (từ M0, chọn 500 ảnh, cùng điểm yếu, cùng cách train), chỉ đổi một thứ:
pool chưa gán nhãn tăng từ 20.000 ảnh lên TOÀN BỘ ảnh train còn lại (~65.900 ảnh = 69.863 − base − dev).
So hai nhánh Random và Targeted, ở pool 20k (đã có) và pool đầy đủ (chạy mới), trên test 10k.

Ba lệnh, chạy trên PC từ thư mục gốc dự án:
  1) python scripts\\scale_full_pool.py prepare     # nhãn YOLO (ẩn) cho ~45.900 ảnh train chưa dùng + danh sách pool_full
  2) python scripts\\scale_full_pool.py run         # vòng 1 Random + Targeted trên pool đầy đủ (cần GPU, ~1–1,5 giờ)
  3) python scripts\\scale_full_pool.py compare     # bảng so sánh -> results/mo_rong_pool.md
Lệnh 2 chạy lại được nếu bị ngắt (bước nào xong sẽ bỏ qua). Cần chạy make_test10k.py trước lệnh 3.
"""
import argparse, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import al_round as A
import eval_slices as E
from bdd_stream import CLASSES, iter_frames, boxes_of
from step4_yolo import yolo_lines

SPLITS = A.PROFILE.parent / "splits"
FULL = "pool_full.txt"
WEAKNESS_R1 = ["rider,motorcycle,bicycle", "truck,bus"]       # điểm yếu vòng 1, giống hệt lần chạy pool 20k
ALDIR_FULL = A.ALDIR / "pool_full"
RUNS_FULL = A.RUNS / "pool_full"


def cmd_prepare(_):
    rels = [l.strip() for l in open(SPLITS / "unused_train.txt", encoding="utf-8") if l.strip()]
    todo = {Path(r).name: r for r in rels if not (A.HIDDEN / Path(r).with_suffix(".txt")).exists()}
    print(f"{len(rels)} ảnh train chưa dùng, {len(todo)} ảnh cần ghi nhãn YOLO (vào thư mục ẩn)")
    if todo:
        f = E.LABELS / "bdd100k_labels_images_train.json"
        n = 0
        for fr in iter_frames(f):
            r = todo.get(fr.get("name"))
            if r is None:
                continue
            dst = A.HIDDEN / Path(r).with_suffix(".txt")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(yolo_lines(boxes_of(fr))) + "\n", encoding="utf-8")
            n += 1
            if n % 5000 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
        assert n == len(todo), f"chỉ ghi được {n}/{len(todo)} nhãn"
    pool = A.read_list(A.LISTS / "pool.txt")
    prefix = pool[0].replace("\\", "/").split("/100k/", 1)[0] + "/100k/"
    full = pool + [prefix + r for r in rels]
    assert len(set(full)) == len(full)
    (A.LISTS / FULL).write_text("\n".join(full) + "\n", encoding="utf-8")
    print(f"Pool đầy đủ: {len(full)} ảnh -> {A.LISTS / FULL}")


def patch():
    """Dùng lại nguyên al_round.py, chỉ đổi pool và thư mục ra để không ghi đè lần chạy pool 20k."""
    orig = A.read_list
    A.read_list = lambda p: orig(A.LISTS / FULL) if Path(p).name == "pool.txt" else orig(p)
    A.ALDIR, A.RUNS = ALDIR_FULL, RUNS_FULL
    A.LOG = A.PROFILE.parent / "NHAT_KY_MO_RONG_POOL.md"

    def evaluate(branch, r, run):
        nm = f"{branch}_full_r{r}"
        for s in ("test10k",):
            if not (E.OUT / f"pred_{nm}_{s}.pkl.gz").exists():
                E.cmd_predict(argparse.Namespace(weights=str(run / "weights" / "best.pt"), name=nm, set=s,
                                                 imgsz=A.CFG["model"]["imgsz"], batch=16, chunk=64))
    A.evaluate = evaluate


def cmd_run(a):
    assert (A.LISTS / FULL).exists(), "chạy 'prepare' trước"
    assert (A.LISTS / "test10k.txt").exists(), "chạy make_test10k.py trước"
    patch()
    groups = [sorted({CLASSES.index(c) for c in g.split(",")}) for g in WEAKNESS_R1]
    if not A.LOG.exists():
        A.LOG.write_text("# Nhật ký · vòng 1 trên pool đầy đủ\n", encoding="utf-8")
    for b in a.branches:
        A.run_branch(b, 1, groups, a.workers)
    print("XONG. Tiếp theo: python scripts\\scale_full_pool.py compare")


def weak_counts(sel_json):
    st = json.loads(Path(sel_json).read_text(encoding="utf-8"))["stats"]
    weak = st.get("rider", 0) + st.get("motorcycle", 0) + st.get("bicycle", 0)
    return weak, st.get("truck", 0) + st.get("bus", 0), st.get("vật", 0)


def cmd_compare(_):
    n_full = len(A.read_list(A.LISTS / FULL))
    rows = ["| Pool | Nhánh | Vật lớp yếu trong 500 ảnh | Truck + bus | Vật/ảnh |", "|---|---|---:|---:|---:|"]
    ratio = {}
    for tag, d, n in (("20k", A.ALDIR, 20000), ("full", ALDIR_FULL, n_full)):
        got = {}
        for b in ("random", "targeted"):
            w, tb, nv = weak_counts(d / b / "r1" / "selection.json")
            got[b] = w
            rows.append(f"| {n:,} | {b} | {w} | {tb} | {nv / 500:.1f} |".replace(",", "."))
        ratio[tag] = got["targeted"] / max(got["random"], 1)
    rows.append("")
    rows.append(f"Hệ số làm giàu (vật lớp yếu Targeted ÷ Random): pool 20k = {ratio['20k']:.1f} lần, "
                f"pool đầy đủ = {ratio['full']:.1f} lần.")
    tmp = A.PROFILE.parent / "_mo_rong_test10k.md"
    subprocess.run([sys.executable, str(Path(__file__).parent / "compare_rounds.py"), "--set", "test10k",
                    "--models", "m0", "random_r1", "targeted_r1", "random_full_r1", "targeted_full_r1",
                    "--pairs", "targeted_r1:random_r1", "targeted_full_r1:random_full_r1",
                    "targeted_full_r1:targeted_r1", "--out", str(tmp)], check=True)
    out = A.PROFILE.parent / "mo_rong_pool.md"
    out.write_text("# Mở rộng pool: 20.000 ảnh -> toàn bộ train (vòng 1)\n\n## Ảnh được chọn\n\n"
                   + "\n".join(rows) + "\n\n## Kết quả trên test 10k\n\n"
                   + tmp.read_text(encoding="utf-8").split("\n", 2)[2], encoding="utf-8")
    tmp.unlink()
    print(out.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prepare")
    r = sp.add_parser("run")
    r.add_argument("--branches", nargs="+", default=["random", "targeted"])
    r.add_argument("--workers", type=int, default=4)
    sp.add_parser("compare")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
