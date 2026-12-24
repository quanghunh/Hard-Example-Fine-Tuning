"""TC-28 … TC-30: chạy lại an toàn (bước đã xong thì bỏ qua) và pool không bị chọn trùng giữa các vòng.

ultralytics trong bộ test là module giả, gọi YOLO() sẽ báo lỗi. Các test dưới đây vì vậy chứng minh
rằng khi kết quả đã có, pipeline KHÔNG train hay dự đoán lại.
"""
import json

import numpy as np

import common as C
import evaluate as EV
import loop as LP
import cli as CLI


def test_tc28_buoc_da_xong_thi_bo_qua_khong_goi_model(root):
    ctx = C.Ctx(1, "resume")
    m0 = ctx.m0_runs / "m0"
    m0.mkdir(parents=True, exist_ok=True)
    (m0 / "DONE").write_text("{}", encoding="utf-8")
    assert LP.train_m0(ctx) == ctx.m0()                          # M0 đã có: không train lại
    run = ctx.runs / "m2_r1"
    run.mkdir(parents=True, exist_ok=True)
    (run / "DONE").write_text("ok", encoding="utf-8")
    assert LP.train_round(ctx, "m2", 1, "ft.txt") == run         # vòng đã xong: không train lại
    P = {"img": np.zeros(0, np.int32), "names": ["a.jpg"]}
    C.save_pkl(P, EV.pred_file(ctx, "m0", "test"))
    assert EV.predict(ctx, "khong_ton_tai.pt", "m0", "test")["names"] == ["a.jpg"]   # dùng lại dự đoán đã lưu


def test_tc28b_du_doan_pool_dung_cache(root):
    ctx = C.Ctx(1, "resume")
    lines = ["./images/train/p/a.jpg"]
    import hashlib
    key = hashlib.md5(("w.pt" + "|" + "|".join(lines)).encode()).hexdigest()[:12]
    C.save_pkl({"a.jpg": {"o": np.zeros((0, 6)), "f": np.zeros((0, 6))}}, ctx.out / "_cache" / f"pool_pred_{key}.pkl.gz")
    assert list(LP.predict_pool(ctx, "w.pt", lines)) == ["a.jpg"]


def test_tc29_pool_con_lai_khong_chua_anh_da_chon(root):
    ctx = C.Ctx(1, "resume")
    pool = [f"./images/train/p/{i}.jpg" for i in range(10)]
    C.write_list(ctx.list_file("pool"), pool)
    C.write_list(LP.round_dir(ctx, "m2", 1) / "selected.txt", pool[:3])
    C.write_list(LP.round_dir(ctx, "m2", 2) / "selected.txt", pool[3:5])
    assert LP.remaining_pool(ctx, "m2", 1) == pool
    assert LP.remaining_pool(ctx, "m2", 3) == pool[5:]
    assert LP.remaining_pool(ctx, "m1", 1) == pool               # mỗi nhánh có pool riêng


def test_tc30_bi_ngat_giua_vong_thi_dung_lai_diem_yeu_da_chot(root):
    ctx = C.Ctx(1, "v2resume")
    assert CLI.weak_da_chon(ctx, 1) is None
    d = LP.round_dir(ctx, "m2", 1)
    C.write_list(d / "selected.txt", ["./images/train/p/0.jpg"])
    (d / "selection.json").write_text(json.dumps({"weaknesses": [{"type": "L1", "group": "xe lớn"},
                                                                 {"type": "L2", "group": "car"}]}), encoding="utf-8")
    assert CLI.weak_da_chon(ctx, 1) == [("L1", "xe lớn"), ("L2", "car")]
