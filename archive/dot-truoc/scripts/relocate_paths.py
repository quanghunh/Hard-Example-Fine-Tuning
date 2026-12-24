"""Đổi đường dẫn tuyệt đối trong data/prepared sau khi chép hoặc clone repo sang máy/thư mục khác.

Danh sách ảnh (lists/*.txt, al/<nhánh>/r<vòng>/*.txt) và các file data*.yaml lưu đường dẫn tuyệt đối,
vì Ultralytics đọc trực tiếp các file này. Chạy một lần sau khi đặt dữ liệu vào data/bdd100k:

    python scripts\\relocate_paths.py                 (dùng thư mục gốc repo hiện tại)
    python scripts\\relocate_paths.py --root "D:/khac/repo"
"""
import argparse, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAT_PREP = re.compile(r"[A-Za-z]:/[^\n]*?/data/(?:dot2|prepared)/")
PAT_IMG = re.compile(r"[A-Za-z]:/[^\n]*?/data/bdd100k/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT.as_posix(), help="thư mục gốc repo, dạng C:/.../ten-repo")
    a = ap.parse_args()
    root = a.root.rstrip("/")
    prep = ROOT / "data" / "prepared"
    files = list(prep.rglob("*.txt")) + list(prep.rglob("*.yaml"))
    files = [f for f in files if "pool_labels_hidden" not in f.parts]
    n = 0
    for f in files:
        s = f.read_text(encoding="utf-8")
        t = PAT_PREP.sub(root + "/data/prepared/", s)
        t = PAT_IMG.sub(root + "/data/bdd100k/", t)
        if t != s:
            f.write_text(t, encoding="utf-8")
            n += 1
    print(f"Đã cập nhật {n}/{len(files)} file. Gốc mới: {root}")


if __name__ == "__main__":
    main()
