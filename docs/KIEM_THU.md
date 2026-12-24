# Tài liệu kiểm thử · M35 Hard Example Fine-Tuning

**Nhóm:** Vạn sự tùy duyên  · **Cập nhật:** 25/12/2026 · **Bộ test:** [`tests/`](../tests/) · **Kết quả lần chạy gần nhất:** 86/86 test đạt

Tài liệu này mô tả nhóm đảm bảo chất lượng pipeline bằng cách nào: kiểm thử tự động cho code, kiểm tra dữ liệu, chạy thử toàn bộ ở quy mô nhỏ, kiểm tra thống kê và kiểm soát chất lượng ngay trong vòng lặp. Yêu cầu được kiểm (FR, NFR) xem ở [Đặc tả và thiết kế](DAC_TA_THIET_KE.md).

---

## 1. Cách chạy

```bash
pip install -r requirements-dev.txt
pytest
```

Chạy từ thư mục gốc repo. Không cần GPU, không cần `ultralytics`, không cần tải BDD100K. Cấu hình ở [`pytest.ini`](../pytest.ini), thư viện ở [`requirements-dev.txt`](../requirements-dev.txt) (numpy, pyyaml, pytest).

Bộ test tự cách ly khỏi dữ liệu thật ([`tests/conftest.py`](../tests/conftest.py)):

- Trước khi import code pipeline, `M35_ROOT` được đặt vào một thư mục tạm. Mọi file test tạo ra (danh sách ảnh, nhãn giả, kết quả) nằm ở đó và bị xoá khi chạy xong. Không test nào đọc hay ghi `data/`, `runs/` hoặc `results/` thật, trừ nhóm TC-31 đến TC-35 chỉ **đọc** kết quả đã commit.
- `ultralytics` và `cv2` được thay bằng module giả: nếu một test lỡ gọi model YOLO hay đọc ảnh thật, test đó báo lỗi ngay.

---

## 2. Chiến lược kiểm thử

Pipeline có phần rẻ, kiểm được tự động (chia tập, phân loại lỗi, chọn ảnh, chấm điểm), và phần đắt cần GPU (train, dự đoán). Nhóm kiểm mỗi phần bằng cách phù hợp với nó:

| Tầng | Kiểm cái gì | Cách làm | Khi nào chạy |
|---|---|---|---|
| **1. Unit test** | Hàm thuần: IoU, nhóm tầng, chia theo tầng, 8 loại lỗi, xếp ưu tiên, quy tắc chốt, điểm chọn ảnh, k-center, ghép và AP, hệ số trúng | `pytest` trên dữ liệu nhỏ tự tạo, mỗi ca có đáp án biết trước | Mỗi lần sửa code |
| **2. End-to-end trên dữ liệu tổng hợp** | Các bước nối với nhau đúng: `split.main()` trên kho giả 26.000 ảnh; `evaluate.report()` có bootstrap trên tập giả 60 ảnh; `loop.select()` trên pool giả 400 ảnh | `pytest`, model được thay bằng dự đoán dựng sẵn | Mỗi lần sửa code |
| **3. Kiểm tra dữ liệu** | Ảnh và nhãn khớp nhau; tỉ lệ tầng khớp kho; không ảnh nào thuộc hai tập; ảnh chọn không trùng giữa các vòng | `assert` trong `split.py`, `prepare.py`, `run_round`; test TC-31 đến TC-33 đọc file kết quả thật | Mỗi lần chia tập, mỗi vòng |
| **4. Chạy thử quy mô nhỏ** | Toàn bộ quy trình có chạy trọn trên dữ liệu thật không, công thức có làm đúng ý đồ không | Chạy hết M0 → 3 vòng → chấm với train 700 · test 300 · val 100 · pool 1.000 trên PC | Trước khi thuê GPU |
| **5. Kiểm tra thống kê** | Chênh lệch giữa các model có thật hay do may rủi | Bootstrap ghép cặp 1.000 lần trên ảnh, đánh dấu `*` khi khoảng tin cậy 95% của chênh lệch không chứa 0; chấm thêm trên val đầy đủ 10.000 ảnh | Chấm cuối |
| **6. Kiểm soát chất lượng trong vòng lặp** | Khâu chọn ảnh có trúng điểm yếu không | Hệ số trúng sau mỗi lần chọn; ngưỡng ×1,5; quy tắc tự loại điểm yếu không trúng | Mỗi vòng |
| **7. Kiểm tra không rò nhãn** | Chọn ảnh không dùng nhãn pool; val không dùng để quyết định | Nhãn pool ở thư mục ẩn; test chọn ảnh khi không có file nhãn pool nào; test chỉ ảnh được chọn mới được mở nhãn | Mỗi lần sửa code |

---

## 3. Danh sách test case

Cột "Kết quả" là kết quả của lần chạy ở mục 4. Mỗi hàm test có mã TC trong tên (ví dụ `test_tc12_...`), nên tra từ bảng sang code được ngay.

### 3.1 Tiện ích chung và đọc dữ liệu

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-01 | `iou_mat` đúng giá trị | Hộp trùng, chồng nửa, tách rời | 1 · 1/3 · 0 | Đạt |
| TC-01b | `iou_mat` đối xứng, trong [0, 1] | 20 hộp ngẫu nhiên | Ma trận đối xứng, đường chéo 1 | Đạt |
| TC-02 | Nhóm thời điểm, thời tiết, mật độ đúng biên | `night`, `foggy`, 10 / 11 / 25 / 26 vật... (17 ca) | Ngày/Đêm/Bình minh; tốt/xấu/không rõ; ≤ 10 thưa, 11–25 vừa, > 25 đông | Đạt |
| TC-03 | Điều kiện khó cho L6 | 4 tổ hợp thời điểm × thời tiết | Chỉ đêm hoặc trời xấu là khó | Đạt |
| TC-04 | `subset_gt` lấy nhãn tập con | 3 ảnh, lấy 2 theo thứ tự đảo | Đúng thứ tự, đúng số vật, chỉ số ảnh đánh lại | Đạt |
| TC-05 | Đường dẫn danh sách | Dòng có dấu `\` của Windows | Đổi đúng sang đường dẫn tương đối và tên ảnh | Đạt |
| TC-06 | Cấu hình và cỡ tập | `Ctx(1)`, `Ctx(10)` | 700/300/100/1.000 và 7.000/3.000/1.000/10.000; test chạy trong thư mục tạm | Đạt |
| TC-06b | File dữ liệu cho Ultralytics | `yaml_data` | Có `nc: 10` và đủ 10 tên lớp | Đạt |
| TC-07 | Đọc JSON theo từng phần | 50 ảnh, khúc đọc 7 byte / 64 byte / 1 MB | Đủ 50 ảnh, đúng thứ tự, kể cả khi object bị cắt ngang | Đạt |
| TC-07b | Mảng rỗng | `[]` | Không trả ảnh nào | Đạt |
| TC-08 | `boxes_of` | Tên lớp gốc (`person`, `motor`), hộp tràn khung, hộp < 1 px, lớp lạ | Đổi tên đúng, cắt về 1280 × 720, bỏ hộp hỏng và lớp lạ, giữ cờ che/cắt mép | Đạt |
| TC-08b | Nhãn YOLO | Hộp phủ cả ảnh, hộp nhỏ | `2 0.500000 0.500000 1.000000 1.000000`; toạ độ chuẩn hoá đúng | Đạt |

### 3.2 Chia tập

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-09 | `stratified` đúng tổng, đúng tỉ lệ | Kho giả 5.000 ảnh, 27 tầng; N = 1, 37, 700, 1.000, 3.000 | Đúng N ảnh, không trùng, mỗi tầng = ⌊N·K_s/K⌋ hoặc +1 | Đạt |
| TC-09b | Dồn phần lẻ cho tầng lẻ lớn nhất | 3 tầng 5/3/2 ảnh, N = 3 | 1/1/1 (không phải 2/1/0) | Đạt |
| TC-09c | Tất định theo seed | Cùng seed, khác seed | Cùng seed cho cùng kết quả | Đạt |
| TC-10 | `load_profile` gán tầng | 2 dòng CSV | (Đêm, xấu, đông), (Bình minh/hoàng hôn, tốt, thưa) | Đạt |
| TC-11 | `split.main()` end-to-end: cỡ tập | Kho giả 24.000 ảnh train + 2.000 ảnh val | 7.000/3.000/1.000/10.000 và 700/300/100/1.000 | Đạt |
| TC-11b | Không trùng, đúng nguồn | Như trên | Không ảnh nào thuộc hai tập; val chỉ từ kho val; bản nhỏ ⊂ bản chính thức | Đạt |
| TC-11c | Tỉ lệ tầng khớp kho | Như trên | Mọi tầng lệch < 0,2 điểm % | Đạt |
| TC-11d | File báo cáo | Như trên | Có `SPLIT.md`; `profile.csv` lọc còn 22.000 ảnh | Đạt |

### 3.3 Phân loại lỗi, xếp ưu tiên, quy tắc chốt

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-12 | Mỗi loại L1–L8 có ít nhất một ca | 2 ảnh (ngày, đêm), 11 vật bố trí cho từng loại, 6 hộp dự đoán | L1 1 · L2 1 · L3 2 · L4 1 · L5 2 · L6 1 · L7 1 · L8 2; L1 ghi đúng lớp bị nhầm; lớp train không tính | Đạt |
| TC-12b | Không đếm trùng | Như trên | Tổng lỗi = số vật sót + số báo nhầm; mỗi hộp sai đếm đúng một lần | Đạt |
| TC-12c | Model hoàn hảo | Dự đoán trùng khít nhãn | Không có lỗi | Đạt |
| TC-13 | `rank` (bản đầu) | Bộ lỗi giả 6 điểm yếu | Ưu tiên = tích 4 mục; lỗi vượt ≤ 0 thì ảnh hưởng 0; chọn 2 điểm yếu khác nhau, ưu tiên giảm dần | Đạt |
| TC-14 | `rank_v2` điều kiện loại | Như trên, quy mô nhỏ | Loại đúng khi < 10 lỗi, khi lỗi vượt ≤ 0; ảnh hưởng cộng lại 100%; ưu tiên = ảnh hưởng × sửa được × an toàn | Đạt |
| TC-14b | Loại khi pool thiếu ảnh | Pool 30 ảnh: 3 có xe lớn, 27 có car; cần 5 | Xe lớn bị loại (3 < 10), car không | Đạt |
| TC-15 | Quy tắc tự loại sau 2 vòng | Lỗi 100 → 99 → 98, và 100 → 90 → 80 | Loại ca đầu (giảm < 5%), giữ ca sau | Đạt |
| TC-15b | Quy tắc loại khi chọn không trúng | Hệ số 1,2 / 2,0, lỗi tăng hoặc giảm (3 ca) | Chỉ loại khi hệ số < 1,5 **và** lỗi không giảm | Đạt |
| TC-16 | Chốt: khác nhóm lớp, tối đa 1 vật nhỏ | 4 ứng viên, ưu tiên 50/40/35/30 | Chốt L3 × traffic sign và L5 × car | Đạt |
| TC-16b | Nhân 1,5 cho nhóm tụt recall | Recall pedestrian 50% → 48% | L4 × pedestrian lên đầu (60), chốt L4 × pedestrian và L2 × traffic sign | Đạt |

### 3.4 Chấm điểm

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-17 | Ghép tham lam theo độ tin cậy | 1 vật, 2 hộp trùng | Hộp tin cậy cao hơn khớp, hộp kia thành báo trùng | Đạt |
| TC-17b | Không ghép sai | Sai lớp; IoU 0,4; khác ảnh; IoU 0,7 | Chỉ ca IoU 0,7 khớp | Đạt |
| TC-17c | Lọc theo ngưỡng tin cậy | Hộp đúng, conf 0,2 | Khớp khi không lọc, không khớp khi lọc 0,25 | Đạt |
| TC-18 | AP 101 điểm | Xếp hạng hoàn hảo, đúng trước sai, sai trước đúng, chỉ tìm nửa | Hoàn hảo = 0,995; đúng trước sai > sai trước đúng; mọi AP trong [0, 1] | Đạt |
| TC-19 | `Scorer` và trọng số bootstrap | 20 ảnh, dự đoán hoàn hảo | Recall 1, precision 1, mAP50 0,995, không đổi khi lấy mẫu lại ảnh | Đạt |
| TC-19b | Recall cấp vật | 40 ô tô, sót 10 | Recall 0,75 | Đạt |
| TC-20 | `report()` end-to-end có bootstrap | 60 ảnh, model tốt và model sót 1/3 số ô tô, 200 lần bootstrap | Recall 180/240; chênh lệch âm và có ý nghĩa; bảng có dấu `*` | Đạt |
| TC-20b | Bootstrap tất định | Hai lần cùng seed | Khoảng tin cậy giống hệt | Đạt |

### 3.5 Chọn ảnh, mở nhãn, hệ số trúng

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-21 | Điểm bất định đơn điệu | conf 0,5 / 0,7 / 0,99; lật ảnh khớp, mất hộp, đổi lớp | conf 0,5 cho 0,5; càng chắc càng thấp; lật ảnh không khớp thì cao hơn | Đạt |
| TC-21b | Chỉ lấy top-k | 5 hộp bất định + 15 hộp chắc chắn | top-5 = 0,5; top-20 thấp hơn hẳn | Đạt |
| TC-22 | Điểm điểm yếu bản đầu | 2 hộp car + 1 hộp người | Tổng conf của nhóm; ảnh không đủ điều kiện = 0 | Đạt |
| TC-22b | Điểm theo loại lỗi (bản v2) | Cặp khác lớp chồng, cách xa, cùng lớp; hộp bị che; ảnh đêm | L1 = min conf của cặp khác lớp; L5 chỉ tính hộp bị chồng; L6 = 0 khi ảnh không khó | Đạt |
| TC-23 | k-center đúng số lượng | 40 ảnh lấy 12; 5 ảnh lấy 12 | 12 ảnh không trùng; lấy hết khi không đủ | Đạt |
| TC-23b | k-center tôn trọng trần mỗi tầng | 3 tầng × 10 ảnh, tầng A trải rộng nhất, k = 9, trần 3 | Đúng 3/3/3; trần không giữ được thì vẫn đủ k | Đạt |
| TC-23c | k-center chọn đa dạng | 2 cụm điểm | Ảnh thứ hai thuộc cụm còn lại | Đạt |
| TC-24 | Ngân sách mỗi vòng | Quy mô nhỏ và chính thức | 100 / 30 và 1.000 / 300 | Đạt |
| TC-25 | Thành phần 60/30/10, **không có nhãn pool** | Pool giả 400 ảnh, không có file nhãn pool nào | 30/30/30/10, 100 ảnh không trùng | Đạt |
| TC-25b | Tất định, trần tầng khi chọn | Như trên, chạy hai lần | Cùng kết quả; mỗi phần không tầng nào quá 12 ảnh | Đạt |
| TC-25c | Ghi nhận: pool ít ảnh có điểm yếu | Chỉ 5 ảnh có xe lớn | Phần đó 5 ảnh, phần ngẫu nhiên bù lên 35, tổng vẫn 100 | Đạt |
| TC-26 | Chỉ mở nhãn ảnh được chọn | 5 nhãn ẩn, chọn 2 | Đúng 2 nhãn được mở, 3 nhãn vẫn ẩn | Đạt |
| TC-27 | Đếm lỗi theo ảnh | 3 lỗi trên 3 ảnh | Đúng số lỗi từng ảnh | Đạt |
| TC-27b | Hệ số trúng | Test 1 lỗi L7 × car mỗi ảnh; phần chọn 2 lỗi mỗi ảnh | Hệ số 2,0; phần ngẫu nhiên 0 | Đạt |

### 3.6 Chạy lại an toàn

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-28 | Bước đã xong thì bỏ qua | M0 và vòng 1 có `DONE`; dự đoán đã lưu | Không gọi YOLO (module giả sẽ báo lỗi nếu gọi) | Đạt |
| TC-28b | Dự đoán pool dùng cache | Cache theo mã băm model + danh sách ảnh | Đọc lại cache, không dự đoán | Đạt |
| TC-29 | Pool còn lại bỏ ảnh đã chọn | Pool 10 ảnh, vòng 1 chọn 3, vòng 2 chọn 2 | Vòng 3 còn 5 ảnh; mỗi nhánh có pool riêng | Đạt |
| TC-30 | Bị ngắt giữa vòng thì dùng lại điểm yếu đã chốt | `selection.json` của vòng 1 | Trả về đúng 2 điểm yếu đã chốt | Đạt |

### 3.7 Kiểm tra trên kết quả thật đã commit

| Mã | Mục đích | Đầu vào | Kỳ vọng | Kết quả |
|---|---|---|---|---|
| TC-31 | Chia tập thật đủ 27 tầng, đúng cỡ | `results/SPLIT.md` | Kho train 69.863, kho val 10.000; 7.000/3.000/10.000/1.000 và 700/300/1.000/100 | Đạt |
| TC-31b | Mỗi tầng lệch dưới 1 ảnh | Như trên, 4 tập chính thức | Mọi tầng lệch số chính xác < 1 ảnh và < 0,1 điểm % | Đạt |
| TC-32 | Ảnh chọn không trùng giữa các vòng | `vong/*/r*/selected.txt` của cả hai lần chạy | Mỗi vòng đúng 1.000 (hoặc 100) ảnh, không chọn lại ảnh đã chọn, đều lấy từ kho train | Đạt |
| TC-33 | Thành phần 60/30/10 | 12 file `selection.json` | Luôn 300/300/300/100 (hoặc 30/30/30/10) | Đạt |
| TC-34 | Hệ số trúng chạy chính thức | 6 file `selection.json` của chạy chính thức | 12 giá trị, đều ≥ ×1,5, từ ×1,9 đến ×3,0 | Đạt |
| TC-35 | Kết quả cuối | `KET_QUA.md` | Ngưỡng 1, 3, 4 đạt, ngưỡng 2 chưa đạt; mAP50 M0 50,0 → M2 51,1 | Đạt |

---

## 4. Kết quả lần chạy pytest

| | |
|---|---|
| Thời điểm | 25/12/2026, 00:42 (giờ Việt Nam) |
| Máy | Máy ảo Linux, không dùng GPU |
| Môi trường | Python 3.13.18 · numpy 2.5.3 · PyYAML 6.0.3 · pytest 9.1.1 |
| Lệnh | `pytest -q` |
| Kết quả | **86 passed** in 1,72 s · 0 failed · 0 skipped |

Số hàm test theo file (một mã TC có tham số chạy thành nhiều test):

| File | Số test |
|---|---:|
| `test_common.py` | 24 |
| `test_bdd_stream.py` | 4 |
| `test_split.py` | 8 |
| `test_errors.py` | 13 |
| `test_evaluate.py` | 8 |
| `test_loop.py` | 14 |
| `test_resume.py` | 4 |
| `test_ket_qua_that.py` | 11 |
| **Tổng** | **86** |

### 4.1 Phát hiện khi viết test

Bộ test **không phát hiện lỗi logic** trong code pipeline. Code pipeline không bị sửa khi viết test. Có ba điểm cần biết khi đọc kết quả:

1. **AP tối đa là 0,995, không phải 1.** `ap101` thêm điểm (recall 1, precision 0) vào cuối, nên đoạn nội suy cuối cùng chỉ được tính một nửa. Ultralytics tính cùng cách. Mọi model bị trừ như nhau nên không đổi kết luận so sánh (TC-18, TC-19).
2. **Một phần điểm yếu có thể ít hơn 30% ngân sách** nếu pool có ít ảnh điểm > 0 cho điểm yếu đó; phần ngẫu nhiên tự bù cho đủ (TC-25c). Ở chạy chính thức điều này không xảy ra: cả 6 lượt chọn đều 300/300/300/100 (TC-33).
3. **L8 rộng hơn cách viết ngắn "hộp không trùng vật nào".** Trong code, L8 là mọi hộp tin cậy ≥ 0,25 không khớp vật nào và không được dùng để giải thích một lỗi L1 hoặc L2: gồm cả hộp trùng lặp lên vật đã tìm được và hộp lệch thừa. Định nghĩa trong [đặc tả, mục 6.2](DAC_TA_THIET_KE.md#62-phân-loại-lỗi-l1l8) ghi theo đúng code.

---

## 5. Kiểm tra dữ liệu đã làm trong dự án

Các con số dưới đây lấy từ file trong repo, nguồn ghi ở cột cuối.

| Kiểm tra | Kết quả | Nguồn |
|---|---|---|
| Ảnh và nhãn khớp nhau | Val: 10.000/10.000 ảnh có nhãn. Train: 69.863 nhãn khớp ảnh; 137 ảnh train không có nhãn, bị bỏ qua | [VAN_DE.md, P-001](VAN_DE.md#p-001), [báo cáo đợt trước](../archive/dot-truoc/docs/BAO_CAO.md) |
| Ảnh nào trong 4 tập cũng có nhãn | `prepare.py` dừng với `assert` nếu thiếu nhãn của bất kỳ ảnh nào; lần chuẩn bị dữ liệu đợt cuối chạy qua | `prepare.py` |
| Không ảnh nào thuộc hai tập | `split.py` dừng với `assert` nếu trùng; bản quy mô nhỏ được `assert` là tập con của bản chính thức | `split.py`, TC-11b |
| Tỉ lệ tầng khớp kho | Tỉ lệ đêm, thời tiết xấu, ảnh đông, ảnh thưa của mọi tập khớp kho tới 0,1 điểm %. Theo từng tầng trong 27 tầng, bốn tập chính thức lệch tối đa 0,05 điểm % và dưới 1 ảnh so với số chính xác | [SPLIT.md](../results/SPLIT.md), TC-31b |
| Ảnh chọn không trùng giữa các vòng, đúng ngân sách | 6 lượt × 1.000 ảnh (chạy chính thức) và 6 lượt × 100 ảnh (chạy thử), không ảnh nào bị chọn hai lần trong cùng nhánh | `vong/*/r*/selected.txt`, TC-32 |
| Train tất định | Tuần 5: hai lần train M0 cùng seed và chế độ deterministic cho kết quả trùng khớp tới epoch 41 | [báo cáo đợt trước](../archive/dot-truoc/docs/BAO_CAO.md) |
| Nhãn YOLO vẽ lại đúng vật | Tuần 5: vẽ khung từ file YOLO lên ảnh, khung khớp vật | [báo cáo đợt trước](../archive/dot-truoc/docs/BAO_CAO.md), TC-08b |

---

## 6. Chạy thử quy mô nhỏ: kiểm tra toàn hệ thống

Trước khi thuê GPU, nhóm chạy trọn quy trình trên PC (RTX 5050 8 GB, Docker) với train 700 · test 300 · val 100 · pool 1.000. Mục đích là **tìm lỗi**, không kết luận về model. Lần chạy đầu tìm ra 6 vấn đề và cả 6 được sửa trước khi chạy chính thức ([báo cáo, mục 5](bao-cao/BAO_CAO_DOT_CUOI.md#5-bước-3--chạy-thử-quy-mô-nhỏ-kiểm-tra-công-thức-trước-khi-chạy-chính-thức), [QĐ-007](SO_QUYET_DINH.md#qđ-007)):

| # | Vấn đề phát hiện | Cách sửa |
|---|---|---|
| 1 | Chọn lại cùng một điểm yếu dù lỗi không giảm (L1 × xe lớn ở cả 6 lượt, lỗi 62 → 48 → 60 → 54) | Phiếu phân tích mỗi vòng, quy tắc tự loại |
| 2 | Ảnh chọn không đúng loại lỗi (L2 × car thực chất chọn ảnh nhiều xe) | Điểm ảnh riêng cho từng loại lỗi |
| 3 | Không biết ảnh chọn có trúng không | Đo hệ số trúng |
| 4 | Model bị "sốc" khi fine-tune (cả hai nhánh tụt khoảng 2,5 điểm ở vòng 1) | lr0 3e-4 → 1e-4, warmup 2, khóa 10 lớp đầu |
| 5 | Xếp ưu tiên quá thô | Ảnh hưởng thành số liên tục, tối thiểu số lỗi |
| 6 | Ngưỡng thành công đo sai nhóm | Đo trên nhóm được nhắm nhiều lượt nhất |

Chạy thử lần hai sau khi sửa: không còn sốc ở vòng 1, M2 vòng 3 đạt 49,8 mAP50 trên val 100 ảnh so với M0 45,4.

---

## 7. Kiểm tra thống kê và kiểm soát chất lượng

- **Bootstrap ghép cặp.** Mọi bảng chấm cuối có khoảng tin cậy 95% từ 1.000 lần lấy mẫu lại ảnh, cùng mẫu cho mọi model. Ví dụ M2 vòng 3 so với M0 trên val 1.000 ảnh: +1,1, khoảng tin cậy [+0,0; +2,3].
- **Hai tập chấm.** Val 1.000 ảnh nhỏ với lớp hiếm (chỉ 50 xe máy), nên chấm thêm trên val đầy đủ 10.000 ảnh. Hai tập cho cùng kết luận; trên tập lớn M2 hơn M0 +0,7 có ý nghĩa.
- **Hệ số trúng.** Ở chạy chính thức, 12/12 phần ảnh nhắm điểm yếu đạt từ ×1,9 đến ×3,0, đều vượt ngưỡng ×1,5 (TC-34).
- **Quy tắc tự loại.** Ở vòng 3, quy tắc loại đúng hai điểm yếu đã nhắm 2 vòng mà lỗi không giảm (L1 × xe lớn 397 → 405, L2 × car 3.878 → 3.918).

---

## 8. Hạn chế và việc còn lại

| Hạn chế | Ảnh hưởng | Việc nên làm |
|---|---|---|
| Không có test tự động cho phần cần GPU (`train_m0`, `train_round`, `predict`, `predict_pool`, `embed`) | Phần này chỉ được kiểm bằng chạy thử quy mô nhỏ và chạy chính thức | Thêm test khói chạy 1 epoch trên 10 ảnh khi có GPU trong CI |
| `phan_tich`, `run_round`, `report.final` chưa có test end-to-end riêng | Các hàm con của chúng đã có test; luồng ghép nối được kiểm bằng hai lần chạy thật | Dựng test với dự đoán giả cho cả một vòng |
| Kết quả chỉ một seed | Chênh lệch cỡ 1 điểm có thể đổi ở seed khác; cận dưới khoảng tin cậy trên val 1.000 ảnh đúng bằng 0 | Chạy lại 2–3 seed ([QĐ-009](SO_QUYET_DINH.md#qđ-009)) |
| Gán nhãn là mô phỏng | Không đo được sai sót và chi phí gán nhãn thật | Thử với một lô gán nhãn thật trên CVAT |
| Chưa có CI | Test phải chạy tay | Thêm GitHub Actions chạy `pytest` mỗi lần push |
