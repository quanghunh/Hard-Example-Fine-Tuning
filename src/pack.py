"""Đóng gói để mang lên GPU thuê (RunPod), và gói kết quả để tải về.

  data(): data/m35_runpod.zip = src/, configs/, notebooks/, docker/, requirements.txt, hướng dẫn RunPod
          + yolo11n.pt + data/prepared (ảnh bản chính thức + toàn bộ val, nhãn, nhãn pool ẩn, danh sách).
          Nhãn ảnh pool đã mở ở lần chạy trước bị loại ra, để pool trên máy thuê bắt đầu "sạch".
  results(ctx): results/m35_ketqua_<bản chạy>.zip = results/<bản chạy> + best.pt của mọi model.
"""
import sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import CODE, DS, RESULTS, ROOT, read_list

CODE_ITEMS = ("src", "configs", "notebooks", "docker", "requirements.txt", "docs/HUONG_DAN_RUNPOD.md")


def data(out=None):
    out = Path(out or ROOT / "data" / "m35_runpod.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    pool_rel = {Path(l.split("images/", 1)[1]).with_suffix(".txt").as_posix()
                for l in read_list(DS / "x10_pool.txt")}
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:      # ảnh jpg đã nén sẵn, không nén lại
        for item in CODE_ITEMS:
            src = CODE / item
            for p in sorted(src.rglob("*")) if src.is_dir() else [src]:
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(CODE))
        if (ROOT / "yolo11n.pt").exists():                            # trọng số khởi đầu, khỏi tải lại
            z.write(ROOT / "yolo11n.pt", "yolo11n.pt")
        for p in DS.rglob("*"):
            if not p.is_file() or p.suffix == ".cache":
                continue
            rel = p.relative_to(DS)
            if rel.parts[0] == "labels" and Path(*rel.parts[1:]).as_posix() in pool_rel:
                continue
            if rel.name.startswith("x1_") or "_r" in rel.name and rel.suffix in (".txt", ".yaml") and rel.parent == Path("."):
                continue                                           # danh sách tạm của lần chạy thử
            z.write(p, Path("data/prepared") / rel)
            n += 1
            if n % 5000 == 0:
                print(f"  đã đóng gói {n} file", flush=True)
    print(f"Xong: {out} ({out.stat().st_size / 2**30:.2f} GB, {n} file dữ liệu)")
    return out


def results(ctx):
    out = RESULTS / f"m35_ketqua_{ctx.tag}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in ctx.out.rglob("*"):
            if p.is_file() and "_cache" not in p.parts:
                z.write(p, Path(f"out_{ctx.tag}") / p.relative_to(ctx.out))
        for p in ctx.runs.glob("*/weights/best.pt"):
            z.write(p, Path(f"models_{ctx.tag}") / f"{p.parts[-3]}.pt")
        for p in ctx.runs.glob("*/results.csv"):
            z.write(p, Path(f"models_{ctx.tag}") / f"{p.parts[-2]}_results.csv")
        if ctx.m0_runs != ctx.runs:                                # bản phụ: M0 nằm ở runs/<bản chính>/m0
            for name, dst in (("weights/best.pt", "m0.pt"), ("results.csv", "m0_results.csv")):
                p = ctx.m0_runs / "m0" / name
                if p.exists():
                    z.write(p, Path(f"models_{ctx.tag}") / dst)
    print(f"Xong: {out} ({out.stat().st_size / 2**20:.0f} MB)")
    return out
