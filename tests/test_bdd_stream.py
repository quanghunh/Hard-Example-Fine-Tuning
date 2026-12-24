"""TC-07, TC-08: đọc nhãn BDD100K theo từng phần và chuyển nhãn (bdd_stream.py, prepare.py)."""
import json

import pytest

import bdd_stream as B
import prepare as PR


def test_tc07_iter_frames_doc_tung_phan_dung_ca_khi_cat_ngang_object(tmp_path):
    frames = [{"name": f"{i}.jpg", "labels": [{"category": "car", "box2d": {"x1": 1, "y1": 2, "x2": 30, "y2": 40}}]}
              for i in range(50)]
    f = tmp_path / "labels.json"
    f.write_text(json.dumps(frames, indent=1), encoding="utf-8")
    for chunk in (7, 64, 1 << 20):                  # chunk nhỏ buộc object bị cắt ngang giữa hai lần đọc
        got = list(B.iter_frames(f, chunk=chunk))
        assert [g["name"] for g in got] == [fr["name"] for fr in frames]


def test_tc07b_iter_frames_mang_rong(tmp_path):
    f = tmp_path / "empty.json"
    f.write_text("[]", encoding="utf-8")
    assert list(B.iter_frames(f, chunk=4)) == []


def test_tc08_boxes_of_doi_ten_lop_cat_mep_va_bo_hop_hong():
    fr = {"labels": [
        {"category": "person", "box2d": {"x1": 10, "y1": 10, "x2": 20, "y2": 40}, "attributes": {"occluded": True}},
        {"category": "motor", "box2d": {"x1": -5, "y1": 700, "x2": 30, "y2": 800}, "attributes": {"truncated": True}},
        {"category": "bike", "box2d": {"x1": 50, "y1": 50, "x2": 50.5, "y2": 90}},     # rộng < 1 px: bỏ
        {"category": "lane", "poly2d": []},                                            # không phải detection: bỏ
        {"category": "drivable area", "box2d": {"x1": 0, "y1": 0, "x2": 9, "y2": 9}},  # lớp lạ: bỏ
    ]}
    out = B.boxes_of(fr)
    assert len(out) == 2
    c, x1, y1, x2, y2, occ, trunc = out[0]
    assert B.CLASSES[c] == "pedestrian" and occ and not trunc
    c, x1, y1, x2, y2, occ, trunc = out[1]
    assert B.CLASSES[c] == "motorcycle" and trunc
    assert (x1, y2) == (0.0, 720.0)                 # cắt về khung ảnh 1280 × 720
    assert B.size_px(out[0]) == pytest.approx((10 * 30) ** 0.5)


def test_tc08b_yolo_lines_chuan_hoa_dung():
    line = PR.yolo_lines([(2, 0.0, 0.0, 1280.0, 720.0, False, False), (9, 100.0, 200.0, 164.0, 248.0)])
    assert line[0] == "2 0.500000 0.500000 1.000000 1.000000"
    cls, cx, cy, w, h = line[1].split()
    assert cls == "9"
    assert float(cx) == pytest.approx(132 / 1280, abs=1e-6) and float(cy) == pytest.approx(224 / 720, abs=1e-6)
    assert float(w) == pytest.approx(64 / 1280, abs=1e-6) and float(h) == pytest.approx(48 / 720, abs=1e-6)
