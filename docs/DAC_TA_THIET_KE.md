# Đặc tả và thiết kế · M35 Hard Example Fine-Tuning

**Nhóm:** Vạn sự tùy duyên  · **Cập nhật:** 13/12/2026 · **Phiên bản code:** `src/`

Tài liệu này nói hệ thống **phải làm gì** (yêu cầu) và **làm bằng cách nào** (thiết kế, thuật toán, tham số). Mọi tên hàm, tên file và tham số lấy đúng từ code và [`configs/config.yaml`](../configs/config.yaml). Mọi con số kết quả lấy từ [`KET_QUA.md`](../results/chinh-thuc/KET_QUA.md) và [báo cáo chi tiết](bao-cao/BAO_CAO_DOT_CUOI.md).

Sơ đồ lớp, module và luồng dữ liệu ở [Kiến trúc](KIEN_TRUC.md). Cách kiểm thử ở [Tài liệu kiểm thử](KIEM_THU.md).

**Mục lục:** [1. Mục tiêu](#1-mục-tiêu-và-phạm-vi) · [2. Yêu cầu chức năng](#2-yêu-cầu-chức-năng) · [3. Yêu cầu phi chức năng](#3-yêu-cầu-phi-chức-năng) · [4. Đặc tả dữ liệu](#4-đặc-tả-dữ-liệu) · [5. Thiết kế module](#5-thiết-kế-từng-module) · [6. Thuật toán](#6-thuật-toán-chính) · [7. Tham số](#7-tham-số-cấu-hình) · [8. Tiêu chí thành công](#8-tiêu-chí-thành-công-đã-chốt-trước) · [9. Quyết định](#9-quyết-định-thiết-kế)

---

## 1. Mục tiêu và phạm vi

### 1.1 Bài toán

Model YOLO11n nhận diện 9 loại vật thể giao thông trong ảnh camera hành trình BDD100K. Ảnh thô thì nhiều, ảnh có nhãn mới đắt. Hệ thống phải trả lời hai câu hỏi:

1. **Gán nhãn ảnh nào** để model tiến bộ nhiều nhất, khi chưa biết nhãn của ảnh đó?
2. **Fine-tune thế nào** để sửa điểm yếu mà không làm model quên những gì đã học?

### 1.2 Mục tiêu

- Xây một vòng lặp lặp lại được: *phân tích lỗi → chốt điểm yếu → chọn ảnh không nhìn nhãn → mở nhãn → fine-tune → chấm*.
- So sánh công bằng hai cách fine-tune: **M2** (60% ảnh cũ + 40% ảnh mới) và **M1** (chỉ ảnh mới), cùng điểm xuất phát M0, cùng công thức chọn ảnh, cùng thiết lập train.
- Kết luận dựa trên một tập chấm **chưa từng dùng để ra quyết định** (val niêm phong), có khoảng tin cậy.

### 1.3 Phạm vi

| Trong phạm vi | Ngoài phạm vi |
|---|---|
| Ảnh BDD100K 100K có nhãn (69.863 train + 10.000 val), 10 lớp detection | Tập test chính thức của BDD100K (không có nhãn công khai) |
| YOLO11n, ảnh 960 px | So sánh nhiều kiến trúc model |
| Gán nhãn **mô phỏng**: nhãn pool có sẵn nhưng giấu, chỉ mở khi ảnh được chọn | Gán nhãn thật bằng người, đo công gán nhãn |
| 3 vòng, mỗi vòng 1.000 ảnh mới (chạy chính thức) | Nhiều seed, nhiều ngân sách (ghi ở hướng tiếp theo) |

### 1.4 Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **Hard example cấp vật** | Một vật bị model sót (lỗi L1–L7) hoặc một hộp báo nhầm (L8), ở độ tin cậy ≥ 0,25 và IoU 0,5 |
| **Hard example cấp ảnh** | Một ảnh pool chưa có nhãn, được ước lượng từ dự đoán là chứa nhiều lỗi thuộc điểm yếu đang nhắm, hoặc là ảnh model không chắc chắn |
| **Nhóm lớp** | 6 nhóm: pedestrian · lớp yếu (rider, motorcycle, bicycle) · car · xe lớn (truck, bus) · traffic light · traffic sign |
| **Điểm yếu** | Một cặp *loại lỗi × nhóm lớp*, ví dụ "L1 × xe lớn" |
| **Hệ số trúng** | Số lỗi đúng điểm yếu trên mỗi ảnh đã chọn ÷ cùng con số trên test. ≥ 1,5 là trúng |
| **Tầng** | Một ô trong lưới thời điểm (3) × thời tiết (3) × mật độ (3) = 27 tầng |
| **Chạy thử quy mô nhỏ** | `SCALE = 1`: train 700 · test 300 · val 100 · pool 1.000 |
| **Chạy chính thức** | `SCALE = 10`: train 7.000 · test 3.000 · val 1.000 (+ val đầy đủ 10.000) · pool 10.000 |

---

## 2. Yêu cầu chức năng

| Mã | Yêu cầu | Hiện thực ở | Kiểm thử |
|---|---|---|---|
| **FR-01** | Khảo sát toàn bộ kho có nhãn: mỗi ảnh một dòng gồm thời điểm, thời tiết, cảnh, số vật, số vật nhỏ, số vật từng lớp. Đọc file nhãn JSON 1,45 GB theo từng phần, không nạp cả file vào RAM | `src/survey.py`, `bdd_stream.iter_frames`, `bdd_stream.boxes_of` | TC-07, TC-08 |
| **FR-02** | Chia train / test / pool (từ kho train BDD) và val (từ kho val BDD) theo 27 tầng, mỗi tầng lấy n_s = N × K_s / K ảnh; không ảnh nào thuộc hai tập; bản quy mô nhỏ là tập con theo tầng của bản chính thức | `split.stratified`, `split.main` | TC-09 … TC-11, TC-31 |
| **FR-03** | Chuyển nhãn sang định dạng YOLO; **giấu nhãn pool** ở thư mục riêng; lưu nhãn đầy đủ (kèm cờ bị che, cắt mép) để phân loại lỗi | `prepare.yolo_lines`, `prepare.main` | TC-08b |
| **FR-04** | Train M0 trên train, chọn checkpoint trên test | `loop.train_m0` | TC-28 (phần bỏ qua khi đã có) |
| **FR-05** | Phân mỗi vật bị sót và mỗi hộp báo nhầm vào **đúng một** trong 8 loại L1–L8 theo định nghĩa đo được (mục 6.2) | `errors.classify` | TC-12, TC-12b, TC-12c |
| **FR-06** | Xếp ưu tiên điểm yếu theo ảnh hưởng × khả năng sửa bằng dữ liệu × mức an toàn, kèm điều kiện loại | `errors.rank` (M1), `errors.rank_v2` (M2) | TC-13, TC-14, TC-14b |
| **FR-07** | Chốt 2 điểm yếu cho M2 mỗi vòng theo bộ quy tắc viết sẵn, ghi phiếu phân tích và lý do chốt | `loop.phan_tich`, `loop.de_xuat` | TC-15, TC-15b, TC-16, TC-16b |
| **FR-08** | Chọn B ảnh từ pool còn lại **không đọc nhãn pool**: 300 / 300 / 300 / 100 (điểm yếu 1, điểm yếu 2, bất định, ngẫu nhiên) ở chạy chính thức; lấy dư 4 lần ứng viên, lọc đa dạng k-center, mỗi tầng ≤ 40% | `loop.select`, `loop.k_center`, `loop.uncertainty_score`, `loop.weakness_score`, `loop.weakness_score_v2` | TC-21 … TC-25c, TC-33 |
| **FR-09** | Mở nhãn đúng những ảnh đã chọn; ảnh đã chọn không được chọn lại ở vòng sau | `loop.reveal`, `loop.remaining_pool` | TC-26, TC-29, TC-32 |
| **FR-10** | Đo hệ số trúng của từng phần ảnh sau khi mở nhãn | `loop.hit_rate`, `loop.errs_per_image` | TC-27, TC-27b, TC-34 |
| **FR-11** | Fine-tune M2 trên B ảnh mới + 1,5 × B ảnh cũ bốc theo tầng; M1 trên B ảnh mới; 12 epoch từ model vòng trước, chọn checkpoint trên test | `loop.run_round`, `loop.stratified_old`, `loop.train_round` | TC-28 (phần bỏ qua khi đã có) |
| **FR-12** | Chấm cuối mọi model trên val 1.000 ảnh và val đầy đủ 10.000 ảnh: mAP50 9 lớp, recall và precision ở ngưỡng 0,25, theo lớp, theo nhóm, theo lát cắt; khoảng tin cậy 95% bằng bootstrap ghép cặp 1.000 lần | `evaluate.match`, `evaluate.ap101`, `evaluate.Scorer`, `evaluate.report` | TC-17 … TC-20b |
| **FR-13** | Xuất báo cáo: bảng chấm, 8 loại lỗi trên val, đối chiếu 4 ngưỡng thành công; đóng gói kết quả | `report.final`, `pack.results` | TC-35 |
| **FR-14** | Điều khiển bằng dòng lệnh và notebook: train M0, phân tích từng vòng, chạy từng vòng (chốt tay hoặc theo đề xuất), chạy cả đợt, chấm cuối | `cli.main`, `cli.tat_ca`, `chay_chinh_thuc.ipynb` | TC-30 |

---

## 3. Yêu cầu phi chức năng

| Mã | Yêu cầu | Cách đáp ứng | Bằng chứng |
|---|---|---|---|
| **NFR-01 · Tái lập được** | Cùng dữ liệu và cấu hình cho cùng kết quả | Mọi tham số nằm trong `configs/config.yaml`. Seed 42 cho chia tập; `seed + 1` cho bản quy mô nhỏ; `seed + 1000·r` cho phần ngẫu nhiên khi chọn ảnh vòng r; `seed + r` cho bốc ảnh cũ; train với `seed=42, deterministic=True`; bootstrap `seed=42` | TC-09c, TC-20b, TC-25b. Tuần 5: hai lần train M0 trùng khớp tới epoch 41 ([báo cáo đợt trước](../archive/dot-truoc/docs/BAO_CAO.md)) |
| **NFR-02 · Chạy lại an toàn** | Bị ngắt giữa chừng thì chạy lại đúng lệnh, phần đã xong tự bỏ qua | M0: file `DONE`, có `last.pt` thì `resume`. Vòng: có `selected.txt` thì không chọn lại; có `DONE` thì không train lại; bị ngắt giữa lúc train thì train lại cả vòng (12 epoch). Dự đoán lưu `pred_*.pkl.gz`, dự đoán pool lưu cache theo mã băm của model + danh sách ảnh. `prepare.py --budget` chép ảnh dần | TC-28, TC-28b, TC-30 |
| **NFR-03 · Không rò nhãn** | Lúc chọn ảnh không được dùng nhãn pool; val không được dùng để ra quyết định | Nhãn pool nằm ở `pool_labels_hidden/`, chỉ `reveal()` và `hit_rate()` đọc, và chỉ cho ảnh đã chọn. Mật độ dùng để phân tầng lúc chọn ảnh ước từ số hộp dự đoán, không từ nhãn. Mọi quyết định trong vòng (chốt điểm yếu, chọn checkpoint) dùng test. Val chỉ đọc trong `report.final()` | TC-25 (chọn ảnh khi không có file nhãn pool nào), TC-26 |
| **NFR-04 · Giới hạn tài nguyên** | Chạy được trên GPU 8 GB (chạy thử) và hoàn tất chạy chính thức trong vài giờ GPU thuê | YOLO11n, batch 16, AMP, dự đoán `half=True` theo lô 64 ảnh. Đọc nhãn theo từng phần 16 MB. Chạy chính thức hết khoảng 2 giờ 47 phút trên RTX 4090 ([báo cáo, phụ lục B](bao-cao/BAO_CAO_DOT_CUOI.md#phụ-lục-b--thời-gian-chạy)) | Thời gian ghi trong `NHAT_KY.md` |
| **NFR-05 · Mang đi được** | Chuyển từ PC lên GPU thuê không phải sửa code | Thư mục gốc đổi bằng `M35_ROOT`; file danh sách dùng đường dẫn tương đối `./images/...`; `pack.data()` gói code + ảnh + nhãn, **bỏ nhãn pool đã mở ở lần chạy thử** để pool trên máy thuê bắt đầu "sạch" | |
| **NFR-06 · Truy vết được** | Mỗi quyết định có lý do ghi lại | Mỗi vòng ghi `PHAN_TICH_VONG_r.md/json`, `LY_DO_CHOT_VONG_r.md`, `selection.json`, `NHAT_KY.md`. Quyết định của nhóm ghi ở [sổ quyết định](SO_QUYET_DINH.md) | Các file trong `results/chinh-thuc/` |
| **NFR-07 · Kiểm thử không cần GPU** | Logic cốt lõi kiểm được trên máy thường | `ultralytics` chỉ import bên trong hàm train và dự đoán | 86 test chạy trong khoảng 1,5 giây ([Kiểm thử](KIEM_THU.md)) |

---

## 4. Đặc tả dữ liệu

### 4.1 Lớp

Nhãn giữ **10 lớp** detection của BDD100K. Lớp `train` (tàu) quá hiếm nên **bỏ khỏi chấm điểm** (`NO_AP` trong `common.py`) và không thuộc nhóm lớp nào, nên mọi bảng chấm và bảng lỗi tính trên **9 lớp**.

| id | Lớp | Tên gốc BDD được đổi sang | Nhóm lớp | Mức an toàn |
|---:|---|---|---|---:|
| 0 | pedestrian | person, pedestrian | pedestrian | 3 |
| 1 | rider | rider | lớp yếu | 3 |
| 2 | car | car | car | 2 |
| 3 | truck | truck | xe lớn | 2 |
| 4 | bus | bus | xe lớn | 2 |
| 5 | train | train | (không chấm) | – |
| 6 | motorcycle | motor, motorcycle | lớp yếu | 3 |
| 7 | bicycle | bike, bicycle | lớp yếu | 3 |
| 8 | traffic light | traffic light | traffic light | 1 |
| 9 | traffic sign | traffic sign | traffic sign | 1 |

Đổi tên lớp ở `bdd_stream.ALIAS`. Hộp bị cắt về khung 1280 × 720; hộp rộng hoặc cao dưới 1 px bị bỏ.

### 4.2 Định dạng nhãn YOLO

Mỗi ảnh một file `.txt` cùng tên, mỗi vật một dòng:

```
<id lớp> <x tâm> <y tâm> <rộng> <cao>
```

Bốn số cuối chia cho kích thước ảnh (1280, 720), ghi 6 chữ số thập phân. Ví dụ hộp phủ cả ảnh của lớp car: `2 0.500000 0.500000 1.000000 1.000000`.

### 4.3 File danh sách

| File | Nội dung |
|---|---|
| `data/prepared/splits/x{1,10}/{train,test,val,pool}.txt` | Mỗi dòng `<split>/<thư mục con>/<tên ảnh>` |
| `data/prepared/x{1,10}_{train,test,val,pool}.txt`, `val_full.txt` | Mỗi dòng `./images/<split>/<thư mục con>/<tên ảnh>`, dùng trực tiếp làm `train:` / `val:` của Ultralytics |
| `data/prepared/{bản chạy}_{m1,m2}_r{r}_ft.txt` | Ảnh fine-tune của nhánh ở vòng r |
| `results/{bản chạy}/vong/{m1,m2}/r{r}/selected.txt` | Ảnh mới chọn ở vòng r, cùng định dạng `./images/...` |

### 4.4 `profile.csv`

Mỗi ảnh một dòng, 21 cột (do `survey.py` ghi, `split.py` lọc lại các ảnh dùng tới vào `data/prepared/meta/profile.csv`):

| Cột | Ý nghĩa |
|---|---|
| `image`, `split`, `subdir` | Tên ảnh, kho gốc (`train` / `val`), thư mục con chứa ảnh |
| `weather`, `timeofday`, `scene` | Thuộc tính ảnh gốc của BDD100K |
| `n_boxes`, `n_small`, `n_tiny` | Số vật, số vật < 32 px, số vật < 16 px (kích thước = căn bậc hai diện tích hộp) |
| `n_occluded`, `n_truncated` | Số vật bị che, bị cắt mép |
| `n_pedestrian` … `n_traffic_sign` | Số vật từng lớp (10 cột, dấu cách đổi thành `_`) |

Nhóm tầng (`common.py`):

| Trục | Hàm | Nhóm |
|---|---|---|
| Thời điểm | `tod_group` | Đêm (`night`) · Bình minh/hoàng hôn (`dawn/dusk`) · Ngày (còn lại) |
| Thời tiết | `wx_group` | tốt (clear, partly cloudy, overcast) · xấu (rainy, snowy, foggy) · không rõ (còn lại) |
| Mật độ | `dens_group` | thưa (≤ 10 vật) · vừa (11–25) · đông (> 25) |

### 4.5 Nhãn đầy đủ và dự đoán (định dạng trong bộ nhớ)

| Cấu trúc | Trường |
|---|---|
| Nhãn `gt_<tập>.pkl.gz` | `names` (list tên ảnh), `img` (chỉ số ảnh của từng vật), `cls`, `xyxy` (toạ độ pixel), `occ`, `trunc` |
| Dự đoán `pred_<model>_<tập>.pkl.gz` | `names`, `img`, `cls`, `conf`, `xyxy`, `weights` (model đã dùng). Dự đoán ở conf ≥ 0,001, NMS IoU 0,7, tối đa 300 hộp |
| Dự đoán pool | `{tên ảnh: {"o": mảng (n, 6) [x1, y1, x2, y2, conf, cls], "f": như "o" nhưng dự đoán trên ảnh lật ngang, đã đổi toạ độ về ảnh gốc}}`, conf ≥ 0,05 |
| `selection.json` | `weaknesses`, `how` (Nhóm chốt / tự động / chọn tay), `composition`, `stats` (số vật từng lớp, ảnh đêm, ảnh đông...), `hit` (hệ số trúng từng phần), `seconds` |

### 4.6 Các tập

| Tập | Lấy từ | Chạy chính thức | Chạy thử | Vai trò |
|---|---|---:|---:|---|
| train | kho train BDD | 7.000 | 700 | Train M0; "ảnh cũ" để M2 ôn lại |
| test | kho train BDD | 3.000 | 300 | Chọn checkpoint, phân loại lỗi, xếp ưu tiên mỗi vòng |
| pool | kho train BDD | 10.000 | 1.000 | Kho chưa gán nhãn; nhãn ẩn, chỉ mở khi được chọn |
| val | kho val BDD | 1.000 | 100 | Niêm phong, chỉ chấm cuối |
| val đầy đủ | kho val BDD | 10.000 | – | Bảng phụ khi chấm cuối |

Kết quả chia thật: [`results/SPLIT.md`](../results/SPLIT.md). Mỗi tầng của bốn tập chính thức lệch tối đa 0,05 điểm % so với kho (TC-31b).

---

## 5. Thiết kế từng module

Đường dẫn: `src/`. Phụ thuộc giữa module xem [Kiến trúc, mục 2](KIEN_TRUC.md#2-sơ-đồ-module).

### 5.1 `common.py`

| | |
|---|---|
| Đầu vào | Biến môi trường `M35_ROOT`, `M35_SCALE`, `M35_VARIANT`; `configs/config.yaml` |
| Đầu ra | Hằng số `ROOT`, `DS`, `CFG`, `CLASSES`, `NO_AP`, `W`, `H`, `SETS` |
| Hàm chính | `Ctx(scale, variant)`: gom mọi đường dẫn theo quy mô (`out`, `runs`, `list_file`, `gt`, `m0`, `weights`, `log`) · `iou_mat(a, b)`: ma trận IoU · `profile()`: đọc thẻ ảnh · `tod_group`, `wx_group`, `dens_group`, `hard_condition` · `load_gt`, `subset_gt` · `yaml_data`: viết file dữ liệu cho Ultralytics · `save_pkl`, `load_pkl`, `read_list`, `write_list` |

### 5.2 `bdd_stream.py`

| | |
|---|---|
| Đầu vào | File nhãn JSON BDD100K (một mảng lớn) |
| Đầu ra | Lần lượt từng ảnh (dict); danh sách hộp `(cls, x1, y1, x2, y2, occluded, truncated)` |
| Hàm chính | `iter_frames(path, chunk=16 MB)`: đọc từng khúc, giải mã từng object bằng `json.JSONDecoder.raw_decode`, object bị cắt ngang thì đọc thêm · `boxes_of(frame)`: đổi tên lớp, cắt hộp về khung ảnh, bỏ hộp hỏng · `size_px(b)` |

### 5.3 `split.py`

| | |
|---|---|
| Đầu vào | `--profile data/profile.csv` |
| Đầu ra | `data/prepared/splits/x{1,10}/*.txt`, `splits/val_full.txt`, `data/prepared/meta/profile.csv`, `results/SPLIT.md` |
| Hàm chính | `load_profile(path)`: đọc và gán tầng · `stratified(rows, n, rng)`: bốc n ảnh theo tầng (mục 6.1) · `main()`: bốc lần lượt train → test → pool từ kho train (ảnh đã lấy bị loại khỏi kho), val từ kho val; bản quy mô nhỏ bốc theo tầng từ bên trong bản chính thức; `assert` không trùng ảnh và bản nhỏ là tập con |

### 5.4 `prepare.py`

| | |
|---|---|
| Đầu vào | Kết quả `split.py`, `data/bdd100k/` |
| Đầu ra | `data/prepared/images/`, `labels/`, `pool_labels_hidden/`, `meta/gt_*.pkl.gz`, file danh sách `x{1,10}_*.txt`, `val_full.txt` |
| Hàm chính | `yolo_lines(boxes)` · `main()`: chép ảnh (bỏ qua ảnh đã chép, `--budget` giây để dừng giữa chừng), đọc nhãn bằng `iter_frames`, `assert` ảnh nào cũng có nhãn, ghi nhãn pool vào thư mục ẩn |

### 5.5 `evaluate.py`

| | |
|---|---|
| Đầu vào | `Ctx`, trọng số model, tên tập |
| Đầu ra | `eval/pred_<model>_<tập>.pkl.gz`; `cham_<tập>_<tag>.md`; dict kết quả `{(lát cắt, model, chỉ số): {value, lo, hi, diff, dlo, dhi}}` |
| Hàm chính | `predict(ctx, weights, name, set_name)`: dự đoán theo lô, lưu lại, có rồi thì đọc lại · `match(P, gt, conf_min)`: ghép tham lam (mục 6.7) · `ap101(rec, prec)` · `sizes(gt)` · `slice_defs(gt)`: 16 lát cắt · `Scorer`: tính recall, precision, mAP50 với một vector trọng số ảnh (dùng cho bootstrap) · `units_for(P, gt)`: mọi đơn vị chấm (lát cắt, nhóm lớp, từng lớp) · `report(ctx, set_name, names, ref, boot, tag, seed)` · `point(ctx, set_name, names)`: số điểm không bootstrap cho phiếu phân tích |

### 5.6 `errors.py`

| | |
|---|---|
| Đầu vào | Dự đoán và nhãn của một tập; dự đoán pool (để ước số ảnh có sẵn) |
| Đầu ra | Danh sách lỗi `{type, group, cls, img[, confused_as]}`; bảng xếp hạng điểm yếu; `loi_<model>.md/json` |
| Hàm chính | `classify(P, gt)` (mục 6.2) · `pool_supply(pool_preds, key)` · `rank(...)`: xếp hạng bản đầu, dùng cho M1 · `rank_v2(...)`: xếp hạng bản v2, dùng cho M2 · `analyze(...)`: classify + rank + ghi file |

### 5.7 `loop.py`

| | |
|---|---|
| Đầu vào | `Ctx`, nhánh (`m1` / `m2`), vòng r, điểm yếu (cho M2) |
| Đầu ra | `vong/<nhánh>/r<r>/selected.txt`, `selection.json`; `PHAN_TICH_VONG_r.*`, `LY_DO_CHOT_VONG_r.md`; model `runs/.../<nhánh>_r<r>/` |
| Hàm chính | `train_m0` · `predict_pool` · `uncertainty_score`, `weakness_score`, `weakness_score_v2` (mục 6.4) · `k_center` (mục 6.5) · `budget`, `need_per_weakness` · `select` (mục 6.5) · `errs_per_image`, `hit_rate` (mục 6.6) · `reveal`, `describe` · `stratified_old` · `selected_before`, `remaining_pool` · `history_m2`, `last_hits_m2` · `phan_tich` · `de_xuat` (mục 6.8) · `run_round` · `train_round` · `best_row` |

### 5.8 `report.py`, `pack.py`, `cli.py`

| Module | Hàm chính |
|---|---|
| `report.py` | `models(ctx)`: liệt kê M0 và các model vòng đã có · `final(ctx)`: thành phần ảnh mỗi vòng, chấm trên val (và val đầy đủ khi `SCALE ≥ 10`), 8 loại lỗi trên val, đối chiếu 4 ngưỡng trên nhóm lớp được M2 nhắm nhiều lượt nhất → `KET_QUA.md` |
| `pack.py` | `data()`: gói code + `yolo11n.pt` + `data/prepared` (bỏ nhãn pool đã mở, bỏ danh sách tạm của lần chạy thử) · `results(ctx)`: gói `results/{bản chạy}` + `best.pt` + `results.csv` |
| `cli.py` | `main()`: các lệnh `m0`, `phan-tich --round r`, `chay --round r (--tu-chot \| --m2 "L1:xe lớn" "L2:car") [--only m1\|m2]`, `tat-ca`, `cuoi` · `tat_ca()`: M0 → 3 vòng (phân tích → nhóm chốt → M2 → M1) → chấm cuối → gói · `weak_da_chon()`: vòng đã chọn ảnh thì dùng lại đúng điểm yếu đã chốt |

---

## 6. Thuật toán chính

### 6.1 Chia tập theo tầng

```
stratified(rows, N, rng):
    nhóm rows theo tầng s; K = |rows|; K_s = số ảnh tầng s
    a_s = N · K_s / K                 # số ảnh chính xác
    n_s = ⌊a_s⌋
    thiếu = N − Σ n_s
    cộng 1 cho `thiếu` tầng có phần lẻ (a_s − n_s) lớn nhất
    trong mỗi tầng: xáo trộn bằng rng, lấy n_s ảnh đầu
```

Hệ quả: mỗi tầng lệch số chính xác dưới 1 ảnh, tổng đúng N.

### 6.2 Phân loại lỗi L1–L8

Ngưỡng: độ tin cậy `conf ≥ 0,25`, ghép đúng khi cùng lớp và `IoU ≥ 0,5`. Kích thước vật = căn bậc hai diện tích hộp nhãn.

```
classify(P, gt):
    tp, gconf = match(P, gt, conf_min = 0,25)
    với mỗi vật g bị sót (gconf[g] < 0) thuộc 9 lớp:
        H = các hộp conf ≥ 0,25 trong cùng ảnh
        nếu ∃ h ∈ H khác lớp với IoU(g, h) ≥ 0,5:          L1  (ghi lớp bị nhầm; h được "giải thích")
        ngược lại nếu ∃ h ∈ H cùng lớp, 0,1 ≤ IoU < 0,5:    L2  (h được "giải thích")
        ngược lại nếu kích thước < 16 px:                    L3
        ngược lại nếu kích thước < 32 px:                    L4
        ngược lại nếu vật bị che hoặc bị cắt mép:            L5
        ngược lại nếu ảnh ban đêm hoặc trời xấu:             L6
        ngược lại:                                           L7
    với mỗi hộp conf ≥ 0,25 không khớp vật nào và chưa được giải thích:   L8
```

- Thứ tự kiểm tra cố định, nên mỗi vật sót có **đúng một** loại. Tổng số lỗi = số vật sót + số hộp L8 (TC-12b).
- L8 gồm mọi hộp sai còn lại: hộp không trùng vật nào, hộp trùng lặp lên vật đã được tìm, và hộp lệch thừa.
- Khi có nhiều hộp thỏa L1 hoặc L2, hộp có IoU lớn nhất được coi là "giải thích" cho vật sót.

| Mã | Mức sửa được bằng thêm dữ liệu (`fixable`) | Lý do |
|---|---:|---|
| L1, L7 | 3 | Thiếu mẫu để phân biệt hoặc để thấy |
| L2, L5, L6 | 2 | Thêm mẫu giúp được một phần |
| L3, L4, L8 | 1 | Giới hạn độ phân giải, hoặc báo nhầm |

### 6.3 Điểm ưu tiên của điểm yếu

Với điểm yếu u = (loại lỗi t, nhóm lớp g):

```
lỗi vượt(u)   = số lỗi(t, g) − số vật(g) × số lỗi(t) / tổng số vật     # phần lỗi nhiều hơn mức chung
```

**Bản đầu (`rank`, dùng cho M1):**

```
ảnh hưởng  = 3 / 2 / 1 theo thứ hạng lỗi vượt (chia ba các điểm yếu có lỗi vượt > 0); lỗi vượt ≤ 0 → 0
đủ ảnh     = 3 nếu ảnh pool có nhóm g > 3 × cần; 2 nếu ≥ 1 × cần; 1 nếu ít hơn    (cần = 300 ở chạy chính thức)
ưu tiên    = ảnh hưởng × sửa được × đủ ảnh × an toàn          (tối đa 81)
chọn 2 điểm yếu ưu tiên cao nhất, khác (nhóm lớp, điều kiện khó)
```

**Bản v2 (`rank_v2`, dùng cho M2):**

```
ảnh hưởng  = 100 × max(lỗi vượt, 0) / Σ lỗi vượt dương        (số %, liên tục)
ưu tiên    = ảnh hưởng × sửa được × an toàn
ưu tiên    = 0 (bị loại) nếu có một trong các lý do:
    - số lỗi < 30 (chạy chính thức) hoặc < 10 (chạy thử)
    - lỗi vượt ≤ 0
    - ảnh pool có nhóm g < 2 × cần
    - (i)  đã nhắm ≥ 2 vòng và lỗi hiện tại > 0,95 × lỗi trước vòng nhắm đầu tiên
    - (ii) vừa nhắm ở vòng r−1, hệ số trúng < 1,5 và lỗi không giảm
```

"Ảnh pool có nhóm g" được ước từ **dự đoán** (ảnh có ít nhất một hộp nhóm g với conf ≥ 0,25; với L6 chỉ đếm ảnh đêm hoặc trời xấu), không từ nhãn (`pool_supply`).

### 6.4 Điểm chọn ảnh (không nhìn nhãn)

Mọi điểm tính trên dự đoán pool ở conf ≥ 0,05. `o` là hộp trên ảnh gốc, `f` là hộp trên ảnh lật đã đổi toạ độ.

**Độ bất định** (`uncertainty_score`):

```
với mỗi hộp i trong o:
    H_i  = −[p log₂ p + (1 − p) log₂(1 − p)],  p = conf_i          # entropy nhị phân, 0..1
    J_i  = 1 − max IoU(i, hộp cùng lớp trong f)                     # 1 nếu lật ảnh thì mất hộp
    s_i  = ½ (H_i + J_i)
điểm ảnh = trung bình 10 giá trị s_i lớn nhất
```

**Điểm yếu, bản đầu** (`weakness_score`, M1): tổng conf các hộp thuộc nhóm g. Với L6 chỉ tính ảnh đêm hoặc trời xấu.

**Điểm yếu, bản v2** (`weakness_score_v2`, M2), theo loại lỗi:

| Loại lỗi | Điểm ảnh |
|---|---|
| L1 nhầm lớp | Σ min(conf_i, conf_j) trên các cặp hộp **khác lớp**, IoU ≥ 0,6, ít nhất một hộp thuộc nhóm g |
| L5 bị che | Σ conf các hộp thuộc nhóm g bị một hộp khác chồng lên với IoU ≥ 0,3 |
| L6 điều kiện khó | Σ conf hộp nhóm g, chỉ ảnh đêm hoặc trời xấu (ảnh khác = 0) |
| L2, L3, L4, L7, L8 | Σ conf hộp nhóm g |

### 6.5 Chọn ảnh mỗi vòng

```
select(pool còn lại, dự đoán, 2 điểm yếu):
    B = 10% cỡ pool                                  # 1.000 ở chạy chính thức
    phần = [điểm yếu 1: 0,3B, điểm yếu 2: 0,3B, bất định: 0,3B]
    tầng ảnh = (thời điểm, thời tiết, mật độ ước từ số hộp conf ≥ 0,25)
    với mỗi phần (k ảnh, hàm điểm):
        ứng viên = 4k ảnh điểm cao nhất trong số chưa chọn, chỉ giữ ảnh điểm > 0 (nếu còn)
        nếu số ứng viên > k:
            X = đặc trưng ảnh từ model (embed), chuẩn hoá độ dài 1
            chọn k ảnh bằng k_center(X, trần mỗi tầng = max(1, ⌊0,4k⌋))
        ngược lại: lấy hết ứng viên
    ngẫu nhiên = bốc B − (số đã chọn) ảnh từ phần còn lại
```

```
k_center(X, k, tầng, trần):
    chọn ảnh đầu tiên (điểm cao nhất)
    d = khoảng cách cosine từ mọi ảnh tới tập đã chọn
    lặp tới khi đủ k:
        lấy ảnh xa nhất chưa chọn mà tầng của nó chưa đủ trần
        (không còn ảnh nào thỏa trần thì lấy ảnh xa nhất bất kể tầng)
        cập nhật d = min(d, khoảng cách tới ảnh vừa chọn)
```

Nếu một phần có ít hơn k ảnh điểm > 0, phần đó nhỏ hơn và phần ngẫu nhiên bù cho đủ B (TC-25c). Ở chạy chính thức, cả 6 lượt chọn đều đúng 300 / 300 / 300 / 100 (TC-33).

### 6.6 Hệ số trúng

Tính sau khi mở nhãn B ảnh vừa chọn. Cả hai vế đếm bằng **model vòng trước**, cùng hàm `classify`:

```
với mỗi phần p và mỗi điểm yếu u:
    a = số lỗi thuộc u trên mỗi ảnh của phần p
    b = số lỗi thuộc u trên mỗi ảnh của test
    hệ số trúng(p, u) = a / b          (b = 0 thì không tính)
```

Ví dụ vòng 1: M0 có 0,13 lỗi "L1 × xe lớn" mỗi ảnh test, phần ảnh chọn cho điểm yếu này có 0,31 mỗi ảnh, hệ số = ×2,3.

### 6.7 Chấm điểm

```
match(P, gt):
    trong mỗi ảnh, mỗi lớp: duyệt dự đoán theo conf giảm dần,
    ghép với vật cùng lớp chưa ghép có IoU lớn nhất nếu IoU ≥ 0,5
AP50 của lớp c   = ap101: precision bao trên, nội suy tại 101 mức recall, tích phân hình thang
mAP50            = trung bình AP50 các lớp có ≥ 10 vật (bỏ lớp train)
recall, precision = ở ngưỡng conf ≥ 0,25
bootstrap        = 1.000 lần lấy mẫu lại ảnh có hoàn lại (seed 42), cùng mẫu cho mọi model (ghép cặp)
KTC 95%          = phân vị 2,5 và 97,5; chênh lệch có ý nghĩa (*) khi KTC của chênh lệch không chứa 0
```

Cách tính AP giống Ultralytics: vì điểm (recall 1, precision 0) được thêm vào cuối, AP tối đa là 0,995 thay vì 1 (TC-18). Mọi model bị ảnh hưởng như nhau nên không đổi kết quả so sánh.

Chọn checkpoint mỗi lần train theo độ phù hợp mặc định của Ultralytics, 0,1 × mAP50 + 0,9 × mAP50-95 trên test (`best_row` đọc lại đúng công thức này).

### 6.8 Quy tắc chốt điểm yếu cho M2 (5 điều)

Viết sẵn sau lần chạy thử, áp dụng như nhau ở cả 3 vòng (`rank_v2` + `de_xuat`):

1. Chỉ xét điểm yếu có ưu tiên > 0 (đã qua các điều kiện loại ở mục 6.3: ≥ 30 lỗi, vượt mức chung, pool đủ 2 × 300 ảnh).
2. **Loại** điểm yếu đã nhắm từ 2 vòng mà lỗi chưa giảm ít nhất 5% so với trước vòng nhắm đầu tiên.
3. **Loại** điểm yếu vừa nhắm ở vòng trước mà hệ số trúng < ×1,5 và lỗi không giảm.
4. Nhóm lớp có recall vật trên test **tụt ≥ 1 điểm** so với M0 được nhân ưu tiên × 1,5.
5. Lấy 2 điểm yếu ưu tiên cao nhất, thuộc **2 nhóm lớp khác nhau**, **tối đa 1 điểm yếu vật nhỏ** (L3 hoặc L4).

Thiếu ứng viên thì nới lần lượt: bỏ giới hạn vật nhỏ, rồi cho phép cùng nhóm lớp, rồi lấy điểm yếu bị loại có lỗi vượt lớn nhất. Mỗi lần nới được ghi vào `LY_DO_CHOT_VONG_r.md`. Ở chạy chính thức không vòng nào phải nới.

Kết quả áp dụng: vòng 1 và 2 chốt L1 × xe lớn và L2 × car; vòng 3 quy tắc 2 loại hai điểm yếu này, nhóm chốt L4 × pedestrian và L5 × xe lớn.

### 6.9 Tập fine-tune

```
M2: ảnh mới (B) + ảnh cũ (round(1,5 × B)) bốc theo tầng từ [train + ảnh M2 đã chọn ở các vòng trước]
M1: chỉ ảnh mới (B)
train tiếp từ model vòng r−1, 12 epoch, chọn checkpoint trên test
```

Ảnh cũ đã có nhãn, nên tầng của chúng tính theo số vật thật trong `profile.csv`.

---

## 7. Tham số cấu hình

Từ [`configs/config.yaml`](../configs/config.yaml).

| Nhóm | Tham số | Giá trị | Lý do |
|---|---|---|---|
| Chung | `seed` | 42 | Tái lập được |
| Chia tập | `split.base_sizes` | train 700 · test 300 · val 100 · pool 1.000 (nhân `SCALE`) | Tỉ lệ 7:3:1 và pool 10 ([QĐ-002](SO_QUYET_DINH.md#qđ-002)) |
| | `split.max_scale` | 10 | Chia bản chính thức trước, bản nhỏ là tập con, nên kết quả chạy thử đại diện cho bản chính thức |
| | `split.strata` | thời điểm × thời tiết × mật độ | 27 tầng như đợt trước, giữ phân bố khớp kho |
| Vai trò tập | `roles` | test: chọn checkpoint và phân tích lỗi · val: chấm cuối · val_full: bảng phụ | Tránh "ôn đúng đề thi" ([QĐ-003](SO_QUYET_DINH.md#qđ-003)) |
| Model | `weights`, `imgsz`, `batch`, `optimizer`, `amp` | yolo11n.pt · 960 · 16 · AdamW · bật | 960 px giảm sót vật nhỏ so với 640 px; vừa GPU 8 GB ([QĐ-004](SO_QUYET_DINH.md#qđ-004)) |
| M0 | `epochs`, `patience` | 60, 60 | Train đủ 60 epoch, không dừng sớm (bài học đợt trước) |
| | `lr0`, `warmup_epochs`, `cos_lr` | 0,001 · 3 · bật | |
| Vòng lặp | `rounds` | 3 | |
| | `new_per_round_frac` | 0,10 | B = 10% pool: 1.000 ảnh mỗi vòng ở chạy chính thức |
| | `split_new` | điểm yếu 0,6 · bất định 0,3 · ngẫu nhiên 0,1 | 60/30/10 như đợt trước ([QĐ-005](SO_QUYET_DINH.md#qđ-005)) |
| | `n_weaknesses` | 2 | |
| | `old_ratio_m2` | 1,5 | Ảnh cũ = 1,5 × B, tức 60% cũ + 40% mới ([QĐ-008](SO_QUYET_DINH.md#qđ-008)) |
| | `candidate_factor` | 4 | Lấy dư 4 lần để k-center có chỗ chọn đa dạng |
| | `max_share_per_stratum` | 0,4 | Không dồn vào một kiểu ảnh |
| | `predict_conf` | 0,05 | Giữ cả hộp tin cậy thấp để đo bất định |
| | `topk_box_mean` | 10 | Điểm bất định = trung bình 10 hộp bất định nhất |
| | `train` | 12 epoch · lr0 1e-4 · lrf 0,1 · warmup 2 · cosine · tắt mosaic 3 epoch cuối · freeze 10 | Bản đầu (lr0 3e-4, warmup 1, không khóa) làm báo nhầm tăng vọt ở vòng 1–2; bản v2 nhẹ tay hơn, áp dụng cho cả M1 và M2 ([QĐ-007](SO_QUYET_DINH.md#qđ-007)) |
| | `l1_pair_iou` | 0,6 | Hai hộp khác lớp chồng nhau ≥ 0,6 nghĩa là model phân vân giữa hai lớp |
| | `l5_overlap_iou` | 0,3 | Hộp bị hộp khác chồng ≥ 0,3 nghĩa là vật có thể bị che |
| | `min_errors` | 10 (chạy thử) · 30 (chạy chính thức) | Điểm yếu quá ít lỗi thì số liệu không ổn định |
| | `min_supply_factor` | 2 | Pool phải có ít nhất 2 × 300 ảnh có nhóm lớp đó |
| Lỗi | `conf`, `match_iou`, `loc_iou_min` | 0,25 · 0,5 · 0,1 | Ngưỡng của định nghĩa L1–L8 |
| | `tiny`, `small` | 16 px · 32 px | Giống lát cắt vật nhỏ của đợt trước |
| | `groups` | 6 nhóm lớp (mục 1.4) | Lớp yếu gộp 3 lớp hiếm để đủ số liệu |
| | `safety` | pedestrian 3, lớp yếu 3, car 2, xe lớn 2, traffic light 1, traffic sign 1 | Sót người và xe hai bánh nguy hiểm nhất |
| | `fixable` | L1 3, L7 3, L2 2, L5 2, L6 2, L3 1, L4 1, L8 1 | Mục 6.2 |
| Chấm | `match_iou`, `conf`, `bootstrap` | 0,5 · 0,25 · 1.000 | Giữ nguyên cách chấm đợt trước để so được |

Tham số không nằm trong `configs/config.yaml` nhưng cố định trong code: dự đoán khi chấm ở conf 0,001, NMS IoU 0,7, tối đa 300 hộp (`evaluate.predict`); lớp cần ≥ 10 vật mới tính AP (`MIN_GT_FOR_AP`); nhân 1,5 khi nhóm lớp tụt recall ≥ 1 điểm (`SIDE_MULT`, `SIDE_DROP` trong `loop.py`); ngưỡng hệ số trúng 1,5 và ngưỡng giảm lỗi 5% (`HIT_OK`, `NO_DROP` trong `errors.py`).

---

## 8. Tiêu chí thành công đã chốt trước

Bốn ngưỡng được chốt **trước khi chạy chính thức** ([kế hoạch, mục 10.2](KE_HOACH.md#102-ngưỡng-thành-công-chốt-trước-khi-chạy-chính-thức-đo-trên-val-1000-ảnh)), đo trên val 1.000 ảnh. Sau lần chạy thử, ngưỡng 2 và 4 được đổi sang đo trên **nhóm lớp được M2 nhắm nhiều lượt nhất** thay vì cố định "lớp yếu" ([QĐ-007](SO_QUYET_DINH.md#qđ-007), chỉnh sửa 6). Ở chạy chính thức, nhóm đó là **xe lớn** (3 lượt).

| # | Ngưỡng | Kết quả | Đạt? |
|---|---|---|---|
| 1 | M2 cuối > M0 về mAP50 tổng, khoảng tin cậy không chứa 0 | +1,1, KTC [+0,0; +2,3]. Trên val đầy đủ: +0,7\* | **Đạt** (sát biên) |
| 2 | Nhóm xe lớn: recall M2 − M0 ≥ +3 điểm | recall +1,0; AP +1,1 | **Chưa đạt** |
| 3 | M2 hơn M1 về mAP50 tổng | +1,8 | **Đạt** |
| 4 | Nhóm xe lớn: recall M2 không kém M1 quá 1 điểm | M2 hơn M1 2,0 điểm | **Đạt** |

**Đạt 3/4.** mAP50 trên val 1.000 ảnh: M0 50,0 · M1 vòng 3 49,3 · M2 vòng 3 51,1. Trên val đầy đủ 10.000 ảnh: M0 48,8 · M1 vòng 3 49,2 · M2 vòng 3 49,5. Phân tích đầy đủ ở [báo cáo chi tiết, mục 7](bao-cao/BAO_CAO_DOT_CUOI.md#7-bước-5--chấm-cuối).

---

## 9. Quyết định thiết kế

Mỗi lựa chọn quan trọng ở trên đều có một mục trong [sổ quyết định](SO_QUYET_DINH.md), kèm bối cảnh, các phương án đã cân nhắc và lý do:

| Quyết định | Liên quan tới |
|---|---|
| [QĐ-001](SO_QUYET_DINH.md#qđ-001) Dùng ảnh BDD100K 100K và nhãn JSON gốc | Mục 4 |
| [QĐ-002](SO_QUYET_DINH.md#qđ-002) Chia tập theo 27 tầng, n_s = N × K_s / K | Mục 6.1 |
| [QĐ-003](SO_QUYET_DINH.md#qđ-003) Tách test (ra quyết định) khỏi val (chấm cuối) | NFR-03, mục 4.6 |
| [QĐ-004](SO_QUYET_DINH.md#qđ-004) 960 px, M0 đủ 60 epoch, fine-tune có warmup | Mục 7 |
| [QĐ-005](SO_QUYET_DINH.md#qđ-005) Chọn ảnh không nhìn nhãn, 60/30/10 | Mục 6.4, 6.5 |
| [QĐ-006](SO_QUYET_DINH.md#qđ-006) 8 loại lỗi L1–L8 và xếp ưu tiên | Mục 6.2, 6.3 |
| [QĐ-007](SO_QUYET_DINH.md#qđ-007) Sáu chỉnh sửa sau chạy thử, quy tắc chốt cố định | Mục 6.3, 6.8 |
| [QĐ-008](SO_QUYET_DINH.md#qđ-008) So sánh M2 với M1, 3 vòng | Mục 6.9 |
| [QĐ-009](SO_QUYET_DINH.md#qđ-009) Đề xuất fine-tune có replay làm mặc định | Mục 8 |

Vấn đề gặp trong lúc làm và chưa có cách xử lý ở [VAN_DE.md](VAN_DE.md).
