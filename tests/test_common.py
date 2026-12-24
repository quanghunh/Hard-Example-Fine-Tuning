"""TC-01 … TC-06: hàm tiện ích dùng chung (common.py)."""
import numpy as np
import pytest

import common as C


def test_tc01_iou_mat_gia_tri_biet_truoc():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10],      # trùng hoàn toàn
                  [5, 0, 15, 10],      # chồng nửa: giao 50, hợp 150
                  [20, 20, 30, 30]],   # tách rời
                 np.float32)
    iou = C.iou_mat(a, b)
    assert iou.shape == (1, 3)
    assert iou[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert iou[0, 1] == pytest.approx(1 / 3, abs=1e-6)
    assert iou[0, 2] == pytest.approx(0.0, abs=1e-9)


def test_tc01b_iou_mat_doi_xung_va_trong_khoang_0_1():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 500, (20, 2))
    wh = rng.uniform(5, 100, (20, 2))
    boxes = np.hstack([xy, xy + wh]).astype(np.float32)
    m = C.iou_mat(boxes, boxes)
    assert np.allclose(m, m.T, atol=1e-6)
    assert np.allclose(np.diag(m), 1.0, atol=1e-5)
    assert (m >= 0).all() and (m <= 1 + 1e-6).all()


@pytest.mark.parametrize("t,g", [("daytime", "Ngày"), ("night", "Đêm"), ("dawn/dusk", "Bình minh/hoàng hôn"),
                                 ("undefined", "Ngày")])
def test_tc02_nhom_thoi_diem(t, g):
    assert C.tod_group(t) == g


@pytest.mark.parametrize("w,g", [("clear", "tốt"), ("partly cloudy", "tốt"), ("overcast", "tốt"),
                                 ("rainy", "xấu"), ("snowy", "xấu"), ("foggy", "xấu"), ("undefined", "không rõ")])
def test_tc02_nhom_thoi_tiet(w, g):
    assert C.wx_group(w) == g


@pytest.mark.parametrize("n,g", [(0, "thưa"), (10, "thưa"), (11, "vừa"), (25, "vừa"), (26, "đông"), (90, "đông")])
def test_tc02_nhom_mat_do_dung_bien(n, g):
    assert C.dens_group(n) == g


def test_tc03_dieu_kien_kho_cho_L6():
    assert C.hard_condition({"timeofday": "night", "weather": "clear"})
    assert C.hard_condition({"timeofday": "daytime", "weather": "rainy"})
    assert not C.hard_condition({"timeofday": "daytime", "weather": "clear"})
    assert not C.hard_condition({"timeofday": "dawn/dusk", "weather": "undefined"})


def test_tc04_subset_gt_giu_thu_tu_va_danh_lai_chi_so(gt_factory):
    gt = gt_factory(["a.jpg", "b.jpg", "c.jpg"],
                    [(0, 2, 0, 0, 10, 10), (1, 0, 0, 0, 5, 5), (2, 3, 1, 1, 9, 9), (2, 4, 2, 2, 8, 8, True)])
    sub = C.subset_gt(gt, ["c.jpg", "a.jpg"])
    assert sub["names"] == ["c.jpg", "a.jpg"]
    assert len(sub["cls"]) == 3                      # 2 vật của c + 1 vật của a, bỏ b
    assert sorted(sub["img"].tolist()) == [0, 0, 1]  # c -> 0, a -> 1
    assert set(sub["cls"][sub["img"] == 0].tolist()) == {3, 4}
    assert sub["cls"][sub["img"] == 1].tolist() == [2]
    assert sub["occ"][sub["cls"] == 4].all()


def test_tc05_duong_dan_danh_sach():
    line = ".\\images\\train\\train_001\\x.jpg"
    assert C.rel_of(line) == "train/train_001/x.jpg"
    assert C.name_of(line) == "x.jpg"
    assert C.abs_path("./images/val/v/y.jpg").replace("\\", "/").endswith("data/prepared/images/val/v/y.jpg")


def test_tc06_cau_hinh_va_ctx(root):
    assert C.ROOT == root                            # test chạy trong thư mục tạm, không đụng dữ liệu thật
    assert len(C.CLASSES) == 10 and C.NO_AP == {C.CLASSES.index("train")}
    assert C.CFG["seed"] == 42
    ctx1, ctx10 = C.Ctx(1, "t"), C.Ctx(10, "t")
    assert [ctx10.size(s) for s in C.SETS] == [7000, 3000, 1000, 10000]
    assert [ctx1.size(s) for s in C.SETS] == [700, 300, 100, 1000]
    assert ctx1.list_file("pool").name == "x1_pool.txt"
    assert ctx1.list_file("m2_r1_ft").name == "chay-thu-t_m2_r1_ft.txt"
    assert ctx1.weights("m2", 0) == ctx1.m0()


def test_tc06b_yaml_data_10_lop(tmp_path):
    f = C.yaml_data(tmp_path / "d.yaml", tmp_path / "tr.txt", tmp_path / "te.txt")
    txt = f.read_text(encoding="utf-8")
    assert "nc: 10" in txt and "9: traffic sign" in txt
