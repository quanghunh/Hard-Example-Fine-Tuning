"""TC-31 … TC-35: kiểm tra dữ liệu trên KẾT QUẢ THẬT đã commit trong results/ (không cần dataset, không cần GPU).

Các test này không chạy lại pipeline. Chúng đọc file kết quả của lần chạy thử quy mô nhỏ (chay-thu) và
lần chạy chính thức (chinh-thuc) để xác nhận các bất biến của thiết kế vẫn đúng trên dữ liệu thật.
"""
import json
import re
from pathlib import Path

import pytest

import common as C

OUT = Path(__file__).resolve().parents[1] / "results"
RUNS = {"chinh-thuc": 1000, "chay-thu": 100}          # bản chạy → số ảnh mới mỗi vòng


def _num(s):
    return int(s.replace(".", "").strip())


def _split_table():
    # Chỉ đọc bảng ở mục 2: bảng tổng quan ở mục 1 cũng có dấu "·" trong cột đầu.
    text = (OUT / "SPLIT.md").read_text(encoding="utf-8").split("## 2.", 1)[1]
    rows = [l for l in text.splitlines()
            if l.startswith("| ") and "·" in l.split("|")[1] and "Thời điểm" not in l]
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in rows]


def test_tc31_split_that_du_27_tang_dung_co_tap():
    P = _split_table()
    assert len(P) == 27
    sums = {name: sum(_num(p[i]) for p in P) for name, i in
            (("kho train", 2), ("train", 4), ("test", 5), ("pool", 6), ("kho val", 7), ("val", 9),
             ("train nhỏ", 10), ("test nhỏ", 11), ("pool nhỏ", 12), ("val nhỏ", 13))}
    assert sums == {"kho train": 69863, "train": 7000, "test": 3000, "pool": 10000, "kho val": 10000, "val": 1000,
                    "train nhỏ": 700, "test nhỏ": 300, "pool nhỏ": 1000, "val nhỏ": 100}


@pytest.mark.parametrize("col,src", [(4, 2), (5, 2), (6, 2), (9, 7)])
def test_tc31b_split_that_moi_tang_lech_duoi_1_anh(col, src):
    """Mỗi tầng s nhận n_s = N·K_s/K làm tròn: lệch so với số chính xác < 1 ảnh, tỉ lệ lệch < 0,1 điểm %."""
    P = _split_table()
    K, N = sum(_num(p[src]) for p in P), sum(_num(p[col]) for p in P)
    for p in P:
        exact = N * _num(p[src]) / K
        assert abs(_num(p[col]) - exact) < 1, p[:2]
        assert abs(_num(p[col]) / N - _num(p[src]) / K) < 0.001, p[:2]


@pytest.mark.parametrize("run,B", RUNS.items())
def test_tc32_anh_chon_khong_trung_giua_cac_vong(run, B):
    for branch in ("m1", "m2"):
        seen = set()
        for r in (1, 2, 3):
            lines = C.read_list(OUT / run / "vong" / branch / f"r{r}" / "selected.txt")
            assert len(lines) == len(set(lines)) == B
            assert not seen & set(lines), f"{run} {branch} vòng {r} chọn lại ảnh đã chọn"
            assert all("/images/train/" in l for l in lines)        # pool lấy từ kho train BDD, không lấy từ val
            seen |= set(lines)


@pytest.mark.parametrize("run,B", RUNS.items())
def test_tc33_thanh_phan_60_30_10(run, B):
    for f in sorted((OUT / run / "vong").glob("*/r*/selection.json")):
        comp = json.loads(f.read_text(encoding="utf-8"))["composition"]
        weak = [v for k, v in comp.items() if k.startswith("điểm yếu")]
        assert weak == [B * 3 // 10] * 2 and comp["bất định"] == B * 3 // 10 and comp["ngẫu nhiên"] == B // 10, f


def test_tc34_he_so_trung_chay_chinh_thuc_deu_dat_1_5():
    """Phần ảnh nhắm điểm yếu phải chứa lỗi đúng loại ≥ 1,5 lần trung bình (ngưỡng 'trúng' đã chốt)."""
    hits = []
    for f in sorted((OUT / "chinh-thuc" / "vong").glob("*/r*/selection.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        for row in j["hit"]:
            for u in j["weaknesses"]:
                w = f"{u['type']}×{u['group']}"
                if row["phần"] == f"điểm yếu {w}":
                    hits.append(row[w]["hệ số"])
    assert len(hits) == 12                                      # 3 vòng × 2 nhánh × 2 điểm yếu
    assert min(hits) >= 1.5
    assert round(min(hits), 1) == 1.9 and round(max(hits), 1) == 3.0


def test_tc35_ket_qua_cuoi_dat_3_tren_4_nguong():
    md = (OUT / "chinh-thuc" / "KET_QUA.md").read_text(encoding="utf-8")
    sec = md.split("## 3. Đối chiếu ngưỡng thành công", 1)[1]
    verdicts = re.findall(r"\| (Đạt|Chưa đạt) \|", sec)
    assert verdicts == ["Đạt", "Chưa đạt", "Đạt", "Đạt"]
    assert "| mAP50 tổng (9 lớp) | 50.0 |" in md and "51.1 (+1.1*)" in md
