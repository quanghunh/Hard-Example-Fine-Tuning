# M35 · Hard Example Fine-Tuning trên BDD100K

**Báo cáo chi tiết đợt cuối** · **Nhóm:** Vạn sự tùy duyên · **Ngày:** 13/12/2026 · **Dữ liệu:** BDD100K thật (69.863 ảnh train, 10.000 ảnh val có nhãn) · **Trạng thái:** hoàn thành

---

## Tóm tắt

- **Câu hỏi của đợt cuối:** khi fine-tune model để sửa điểm yếu, nên học **chỉ ảnh khó mới** (M1) hay **ôn lại ảnh cũ cùng với ảnh khó mới** (M2: 60% cũ + 40% mới)? Và vòng lặp "tìm điểm yếu → chọn ảnh → học lại" có sửa đúng chỗ yếu không?
- **Đợt này làm 5 việc:**
  1. Chia lại dữ liệu theo tỉ lệ train:test:val = 7:3:1 cộng pool 10, theo 27 tầng.
  2. Train model gốc M0 và phân loại lỗi của nó thành **8 loại có định nghĩa đo được**.
  3. Chạy thử ở quy mô nhỏ để kiểm tra công thức, rồi sửa 6 điểm.
  4. Chạy chính thức 3 vòng cho M2 và M1, mỗi vòng thêm 1.000 ảnh.
  5. Chấm cuối trên val niêm phong 1.000 ảnh và trên toàn bộ 10.000 ảnh val.
- **Kết quả chính:**
  - **M2 là model tốt nhất.** mAP50 trên val **51,1**, so với M0 50,0 (**+1,1**, có ý nghĩa) và M1 49,3 (**M2 hơn M1 1,8 điểm**).
  - Trên toàn bộ 10.000 ảnh val, M2 đạt 49,5, hơn M0 **+0,7** (có ý nghĩa).
  - Qua cả 3 vòng, M2 chưa lần nào thấp hơn M0. M1 tụt dưới M0 ở vòng 2 (−1,4 trên val; xe máy −9,9 điểm AP).
- **Ôn ảnh cũ là yếu tố quyết định.** Chỉ học ảnh mới thì model "quên" các lớp hiếm. Ôn 60% ảnh cũ giữ được các lớp đó, và đến vòng 3 các lớp này còn tăng (rider +2,9, xe máy +2,5 điểm AP trên val).
- **Công thức chọn ảnh hoạt động.** Chọn ảnh **không cần nhìn nhãn**, mà phần ảnh nhắm điểm yếu chứa lỗi đúng loại nhiều gấp **2,0 đến 3,0 lần** trung bình, ở mọi vòng.
- **Giới hạn chính:**
  - Thêm 1.000 ảnh trúng điểm yếu mỗi vòng chưa đủ để giảm chính lỗi đó. Phần cải thiện lan rộng ra nhiều lớp thay vì dồn vào điểm yếu được nhắm.
  - Đạt **3/4 ngưỡng thành công** đã chốt trước khi chạy. Ngưỡng chưa đạt: recall nhóm xe lớn chỉ tăng +1,0, chưa tới +3.

---

## 1. Bài toán và ý tưởng

### 1.1 Các đợt trước để lại gì

| Phát hiện từ các đợt trước | Hệ quả cho đợt cuối |
|---|---|
| Fine-tune một lần chỉ trên ca khó làm model **kém đi** so với M0 (mAP50 32,6 → 31,6) | So sánh trực tiếp "chỉ học ca khó" (M1) với "ôn cũ + học mới" (M2) |
| Chia tập theo 27 tầng và công thức n_s = N × K_s / K cho các tập khớp kho tới khoảng 0,1 điểm % | Giữ nguyên cách chia, đổi tỉ lệ thành 7:3:1 + pool 10 |
| Chọn ảnh theo điểm yếu, không nhìn nhãn, tốt hơn chọn ngẫu nhiên (mAP50 47,0 so với 45,2 trên test). Chỉ sau 1 vòng đã vượt Random sau 3 vòng | Giữ công thức chọn ảnh. Bỏ nhánh Random và Oracle, vì câu hỏi này đã được trả lời |
| "Điểm yếu" mới chỉ là một nhóm lớp (ví dụ "lớp yếu"), chưa nói model sai **kiểu gì** | Phân loại lỗi thành 8 loại, mỗi điểm yếu là một cặp **loại lỗi × nhóm lớp** |
| Vật < 16 px bị sót vì độ phân giải, thêm ảnh không giúp | Đánh dấu loại lỗi này là "khó sửa bằng thêm ảnh" khi xếp ưu tiên |

### 1.2 Hard example là gì

**Định nghĩa chung.** Hard example (mẫu khó) là dữ liệu mà **model hiện tại** xử lý sai hoặc không chắc chắn. Model học được nhiều nhất từ những mẫu này, vì các mẫu model đã làm đúng gần như không đóng góp thêm. "Khó" luôn là **tương đối với một model cụ thể**: một ảnh khó với M0 có thể đã dễ với model vòng sau.

**Định nghĩa trong dự án**, ở hai cấp:

| Cấp | Hard example là | Đo bằng |
|---|---|---|
| **Vật** | Một vật thật bị model **sót** (lỗi L1–L7), hoặc một hộp model **báo nhầm** (L8), ở ngưỡng tin cậy 0,25 và IoU 0,5 | Ghép dự đoán với nhãn, phân vào 8 loại lỗi (mục 4.2) |
| **Ảnh** | Một ảnh trong pool **chưa gán nhãn**, được dự đoán là chứa nhiều hard example **thuộc điểm yếu đang nhắm** (một cặp loại lỗi × nhóm lớp), hoặc là ảnh model đang **không chắc chắn** | Điểm chọn ảnh, tính **không cần nhãn** từ dự đoán của model (mục 6.0) |

Ba điểm làm rõ định nghĩa này:

1. **Không dùng nhãn khi chọn.** Ảnh trong pool chưa có nhãn, nên không thể đếm lỗi trực tiếp. Độ "khó" được **ước lượng** từ dự đoán của model, ví dụ: model đặt hai nhãn khác lớp lên cùng một vật, hoặc dự đoán đổi khi lật ảnh. Sau khi mở nhãn, **hệ số trúng** kiểm tra lại ước lượng này. Đợt đầu tiên định nghĩa ảnh khó bằng số lỗi thật (FN + 0,5 × FP), tức là cần nhãn trước khi chọn, nên không dùng được trong thực tế.
2. **Khó phải đúng loại.** Một ảnh có nhiều lỗi chưa chắc là hard example có ích. Ảnh chỉ có nhiều đèn giao thông < 16 px thì rất khó, nhưng thêm ảnh như vậy hầu như không sửa được (giới hạn độ phân giải). Vì vậy hard example được gắn với **điểm yếu có ưu tiên cao**, tức là loại lỗi có thể sửa bằng thêm dữ liệu.
3. **Không chỉ toàn ảnh khó.** Mỗi vòng, 60% ảnh là hard example theo điểm yếu, 30% là hard example theo độ bất định, 10% ngẫu nhiên. Khi fine-tune, M2 trộn thêm 60% ảnh cũ để model không lệch hẳn về ca khó và quên phần còn lại.

### 1.3 Câu hỏi của đợt cuối

1. **Ôn ảnh cũ có cần không?** Với cùng một cách chọn ảnh khó, M2 (60% ảnh cũ + 40% ảnh khó mới) có tốt hơn M1 (chỉ ảnh khó mới) không?
2. **Vòng lặp có sửa đúng chỗ không?** Khi chọn 2 điểm yếu (loại lỗi × nhóm lớp) và chọn ảnh nhắm vào chúng, lỗi đó có giảm không?
3. **Có hơn model gốc không?** M2 cuối có tốt hơn M0 trên một tập chấm chưa từng dùng để quyết định không?

### 1.4 Hai nhánh được so sánh

| | **M2 · phương pháp đề xuất** | **M1 · cách cơ bản** |
|---|---|---|
| Chọn 1.000 ảnh mới mỗi vòng | Cùng công thức, không nhìn nhãn | Cùng công thức, không nhìn nhãn |
| Chọn điểm yếu mỗi vòng | **Nhóm chốt** theo phiếu phân tích và bộ quy tắc cố định (mục 6.1) | Tự động lấy 2 điểm yếu có điểm ưu tiên cao nhất |
| Tập fine-tune mỗi vòng | **1.000 ảnh mới + 1.500 ảnh cũ** (40% / 60%) | **Chỉ 1.000 ảnh mới** |
| Model dùng để chọn ảnh | Model vòng trước của chính M2 | Model vòng trước của chính M1 |
| Cách train | Giống hệt nhau | Giống hệt nhau |

Nhóm quyết định cho M1 tự chạy vòng lặp riêng, thay vì dùng lại ảnh M2 đã chọn, vì: đây là cách một người làm thực tế sẽ dùng, nên phép so là "phương pháp với phương pháp".

Ba câu hỏi ở mục 1.3 quyết định cách tổ chức phần còn lại của báo cáo: Bước 1 và 2 chuẩn bị nền (tập dữ liệu, model gốc, bản đồ lỗi), Bước 3 kiểm tra công thức ở quy mô nhỏ, Bước 4 trả lời câu hỏi 2, Bước 5 trả lời câu hỏi 1 và 3.

---

## 2. Quy trình 5 bước

Để trả lời ba câu hỏi trên, công việc được tổ chức thành 5 bước, bước sau dùng đầu ra của bước trước.

![Quy trình 5 bước](img/so_do_pipeline.png)

| Bước | Việc làm | Đầu ra |
|---|---|---|
| 1 | Chia tập theo 27 tầng | train 7.000 · test 3.000 · val 1.000 · pool 10.000 ảnh |
| 2 | Train M0, phân loại lỗi thành 8 loại, xếp ưu tiên | M0, bảng lỗi, danh sách điểm yếu |
| 3 | Chạy thử toàn bộ quy trình ở quy mô nhỏ | 6 chỉnh sửa trước khi chạy chính thức |
| 4 | Vòng lặp 3 vòng cho M2 và M1 | 6 model, phiếu phân tích và lý do chốt từng vòng |
| 5 | Chấm cuối trên val 1.000 ảnh và val đầy đủ 10.000 ảnh | Bảng so sánh, khoảng tin cậy, đối chiếu ngưỡng thành công |

**Cấu hình chung**

| Hạng mục | Giá trị |
|---|---|
| Model | YOLO11n (khởi tạo từ COCO), ảnh 960 px, batch 16, AdamW |
| M0 | 60 epoch, lr0 0,001, warmup 3, cosine. Chọn checkpoint trên test |
| Fine-tune mỗi vòng | 12 epoch, lr0 0,0001, warmup 2, khóa 10 lớp đầu (backbone), tắt mosaic 3 epoch cuối. Chọn checkpoint trên test |
| Chấm điểm | 9 lớp (bỏ lớp train vì quá hiếm), IoU 0,5. Precision và recall ở ngưỡng tin cậy 0,25. Khoảng tin cậy 95% bằng bootstrap ghép cặp 1.000 lần trên ảnh |
| Máy | GPU RTX 4090 24 GB (thuê theo giờ). Phần chạy thử dùng PC của nhóm (RTX 5050 8 GB, Docker) |
| Tổng thời gian máy | Khoảng 2 giờ 47 phút cho toàn bộ Bước 2, 4, 5 |

Trong báo cáo, dấu **\*** cạnh một chênh lệch nghĩa là khoảng tin cậy 95% không chứa 0, tức chênh lệch có ý nghĩa thống kê.

---

## 3. Bước 1 · Chia tập

Mọi so sánh ở các bước sau chỉ đáng tin nếu các tập dữ liệu công bằng với nhau và tách bạch vai trò. Vì vậy bước đầu tiên là chia tập.

![Sơ đồ chia tập](img/so_do_chia_tap.png)

### 3.1 Cách chia

- **Tầng** = thời điểm (ngày / đêm / bình minh-hoàng hôn) × thời tiết (tốt / xấu / không rõ) × mật độ (thưa ≤ 10 vật, vừa 11–25, đông > 25) = **27 tầng**.
- **Số ảnh lấy từ mỗi tầng:**

> **n_s = N × K_s / K**
>
> N là cỡ tập cần lấy, K_s là số ảnh của tầng s trong kho, K là tổng số ảnh trong kho. Làm tròn xuống; phần còn thiếu dồn cho các tầng có phần lẻ lớn nhất.

- Trong mỗi tầng bốc ngẫu nhiên (seed 42), lần lượt train → test → pool. Không ảnh nào thuộc hai tập.
- train, test, pool lấy từ kho **train** BDD100K. val lấy từ kho **val** BDD100K, tức một nguồn khác hẳn, nên điểm chấm cuối khách quan hơn.

**Ví dụ áp dụng công thức:**

| Tầng | Kho train (K_s) | % kho | train (N = 7.000) | test (3.000) | pool (10.000) | Kho val | val (1.000) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ngày · tốt · vừa | 13.551 | 19,40% | 1.358 | 582 | 1.940 | 1.969 | 197 |
| Đêm · tốt · đông | 3.265 | 4,67% | 327 | 140 | 467 | 486 | 49 |
| Đêm · xấu · đông | 515 | 0,74% | 52 | 22 | 74 | 74 | 7 |
| Đêm · không rõ · đông | 31 | 0,04% | 3 | 1 | 5 | 10 | 1 |

Ví dụ dòng đầu: train = 7.000 × 13.551 / 69.863 = 1.357,8, làm tròn và nhận thêm phần lẻ thành 1.358. Bảng đủ 27 tầng ở Phụ lục A.

### 3.2 Vai trò của từng tập

| Tập | Số ảnh | Dùng để |
|---|---:|---|
| **train** | 7.000 | Train M0. Là "ảnh cũ" để M2 ôn lại mỗi vòng |
| **test** | 3.000 | "Bài kiểm tra thử": chọn checkpoint, phân loại lỗi, xếp ưu tiên điểm yếu mỗi vòng |
| **pool** | 10.000 | Kho ảnh chưa gán nhãn. Nhãn bị giấu, chỉ "mở" khi ảnh được chọn (mô phỏng việc thuê gán nhãn) |
| **val** | 1.000 | "Đề thi thật": niêm phong, chỉ dùng để chấm cuối |
| **val đầy đủ** | 10.000 | Toàn bộ val BDD100K, dùng làm bảng phụ ở bước chấm cuối |

Nhóm quyết định tách tập dùng để quyết định (test) khỏi tập chấm cuối (val), vì: nếu dùng cùng một tập để chọn điểm yếu, chọn checkpoint rồi chấm điểm, model sẽ "ôn đúng đề thi" và điểm cuối bị thổi phồng. Test lớn gấp 3 lần val nên thống kê lỗi mỗi vòng cũng ổn định hơn.

### 3.3 Kết quả chia

| Tập | Số ảnh | Số vật | Vật/ảnh | Đêm | Thời tiết xấu | Ảnh đông | Ảnh thưa | Có lớp yếu | Xe máy | Rider | Xe đạp | Truck | Bus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kho train BDD | 69.863 | 1.286.783 | 18,4 | 40,0% | 15,4% | 20,8% | 22,6% | 9,1% | 3.002 | 4.516 | 7.209 | 29.969 | 11.672 |
| Kho val BDD | 10.000 | 185.517 | 18,6 | 39,3% | 15,2% | 21,3% | 22,4% | 8,8% | 452 | 649 | 1.007 | 4.244 | 1.597 |
| **train** | 7.000 | 128.869 | 18,4 | 40,0% | 15,4% | 20,8% | 22,6% | 8,7% | 259 | 441 | 738 | 3.023 | 1.122 |
| **test** | 3.000 | 55.258 | 18,4 | 40,0% | 15,4% | 20,8% | 22,6% | 8,0% | 123 | 188 | 302 | 1.264 | 490 |
| **pool** | 10.000 | 183.841 | 18,4 | 40,0% | 15,4% | 20,8% | 22,6% | 9,2% | 407 | 620 | 1.059 | 4.205 | 1.627 |
| **val** | 1.000 | 18.594 | 18,6 | 39,4% | 15,2% | 21,2% | 22,4% | 7,8% | 50 | 58 | 111 | 443 | 158 |

- Tỉ lệ ảnh đêm, thời tiết xấu, ảnh đông, ảnh thưa của mọi tập **khớp kho tới 0,1 điểm %**. Tầng nào cũng có ảnh ở mọi tập.
- **Lớp yếu** (rider, xe máy, xe đạp) vẫn hiếm: val 1.000 ảnh chỉ có 50 xe máy, nên khoảng tin cậy của lớp yếu sẽ rộng. Đây là lý do chấm thêm trên toàn bộ 10.000 ảnh val.

![Sáu ảnh thật trong tập val, thuộc 6 tầng khác nhau, kèm khung nhãn theo lớp. Cùng một model phải làm việc ở mọi điều kiện này; chia theo tầng bảo đảm tập nào cũng có đủ các kiểu ảnh.](img/du_lieu/du_lieu_da_dang.jpg)

Có 4 tập đã chia, bước tiếp theo là train model gốc M0 trên tập train và đo xem nó sai ở đâu trên tập test.

---

## 4. Bước 2 · Model gốc M0 và phân loại lỗi

Bước này làm hai việc: tạo điểm xuất phát M0 chung cho cả hai nhánh, và biến định nghĩa hard example cấp vật (mục 1.2) thành con số cụ thể trên tập test.

### 4.1 Train M0

![M0 qua 60 epoch](img/m0_duong_hoc.png)

| | Giá trị |
|---|---|
| Dữ liệu | train 7.000 ảnh, chọn checkpoint trên test 3.000 ảnh |
| Epoch | 60, checkpoint được chọn: epoch 42 |
| Test mAP50 / mAP50-95 (cách chấm của Ultralytics, 10 lớp) | **42,6%** / 23,3% |
| Test theo cách chấm của dự án (9 lớp) | mAP50 46,8 · Precision 69,0 · Recall 63,1 |
| Val 1.000 ảnh / val đầy đủ 10.000 ảnh | mAP50 50,0 / 48,8 |
| Thời gian | 44 phút (khoảng 45 giây/epoch) |

Đường học phẳng dần từ khoảng epoch 40, nên M0 đã gần hội tụ. Mọi so sánh sau đây dùng cách chấm 9 lớp của dự án.

### 4.2 Tám loại lỗi

Mỗi hộp dự đoán (tin cậy ≥ 0,25) được ghép với vật thật. Mỗi vật bị sót và mỗi hộp báo sai được gán **đúng một** loại lỗi, kiểm tra theo thứ tự trong bảng. Vì vậy cộng các loại lại đúng bằng tổng số lỗi, không đếm trùng.

| Mã | Loại lỗi | Định nghĩa đo được | Ví dụ |
|---|---|---|---|
| **L1** | Nhận nhầm lớp | Vật bị sót, nhưng có hộp **khác lớp** trùng vật với IoU ≥ 0,5 | truck bị nhận là car |
| **L2** | Hộp lệch | Có hộp **đúng lớp** nhưng IoU chỉ 0,1–0,5 | hộp xe bị cắt nửa |
| **L3** | Sót vì rất nhỏ | Vật < 16 px | đèn giao thông ở xa |
| **L4** | Sót vì nhỏ | Vật 16–32 px | người đi bộ ở xa |
| **L5** | Sót vì bị che / cắt mép | Vật ≥ 32 px, nhãn ghi bị che hoặc bị cắt mép ảnh | xe bị xe khác che |
| **L6** | Sót vì điều kiện khó | Vật ≥ 32 px, không bị che, ảnh đêm hoặc thời tiết xấu | xe máy ban đêm |
| **L7** | Sót vật rõ (thiếu dữ liệu) | Vật ≥ 32 px, không bị che, ban ngày trời tốt mà vẫn sót | xe to, rõ mà không thấy |
| **L8** | Báo vật không có | Hộp không trùng vật nào (IoU < 0,1) hoặc là hộp trùng lặp | báo biển báo trên tường |

![Mỗi ô là một lỗi thật của M0 trên tập val. Khung xanh là nhãn thật, khung đỏ nét đứt là dự đoán của model (tin cậy ≥ 0,25).](img/du_lieu/tam_loai_loi_minh_hoa.jpg)

L1 đến L7 là **sót vật**, L8 là **báo nhầm**. Một **điểm yếu** để sửa là một cặp **loại lỗi × nhóm lớp**. Có 6 nhóm lớp: pedestrian, lớp yếu (rider, xe máy, xe đạp), car, xe lớn (truck, bus), traffic light, traffic sign.

### 4.3 Lỗi của M0 trên test

Trên test (3.000 ảnh, 55.252 vật), M0 tìm đúng 34.859 vật, sót 20.393 vật (36,9%) và báo nhầm 11.114 hộp.

![8 loại lỗi của M0](img/m0_tam_loai_loi.png)

| Mã | Loại lỗi | Số lỗi | % tổng lỗi | pedestrian | lớp yếu | car | xe lớn | traffic light | traffic sign |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | Nhận nhầm lớp | 770 | 2,4% | 50 | 88 | 112 | **397** | 47 | 76 |
| L2 | Hộp lệch | 6.131 | 19,5% | 444 | 35 | **3.878** | 41 | 1.091 | 642 |
| L3 | Sót vì rất nhỏ | 5.576 | 17,7% | 374 | 44 | 1.729 | 31 | 1.472 | 1.926 |
| L4 | Sót vì nhỏ | 5.199 | 16,5% | 774 | 116 | 2.152 | 145 | 589 | 1.423 |
| L5 | Sót vì bị che / cắt mép | 2.052 | 6,5% | 305 | 138 | 1.074 | 294 | 27 | 214 |
| L6 | Sót vì điều kiện khó | 400 | 1,3% | 96 | 14 | 93 | 10 | 38 | 149 |
| L7 | Sót vật rõ | 265 | 0,8% | 42 | 12 | 19 | 7 | 46 | 139 |
| L8 | Báo vật không có | 11.114 | 35,3% | 863 | 121 | 4.958 | 346 | 2.165 | 2.661 |
| | **Số vật mỗi nhóm** | | | 4.101 | 613 | 30.295 | 1.754 | 8.066 | 10.423 |

![Tỉ lệ sót theo loại lỗi và nhóm lớp](img/m0_loi_theo_nhom.png)

**Nhầm lớp nhiều nhất:** truck → car 240, car → truck 70, bus → truck 70, traffic sign → traffic light 60, bus → car 55.

**Nhận xét:**

- **Báo nhầm (L8) là loại lỗi nhiều nhất**, chiếm 35% tổng lỗi.
- Sót vì vật nhỏ (L3 + L4) chiếm 34%. Kết quả này đúng như các đợt trước: vật nhỏ là nút thắt lớn nhất, nhưng sửa bằng cách thêm ảnh thì khó.
- **Xe lớn bị nhận nhầm lớp rất nặng:** 22,6% số truck và bus bị gọi thành lớp khác, chủ yếu thành car. Đây là lỗi kiểu "thiếu mẫu để phân biệt", có thể sửa bằng cách thêm ảnh.
- L7 (sót vật rõ) chỉ 0,8%. Với 7.000 ảnh train, M0 đã ít khi sót vật to và rõ.

### 4.4 Xếp ưu tiên: chọn lỗi nào để sửa

Mỗi điểm yếu (loại lỗi × nhóm lớp) được chấm điểm ưu tiên:

> **Ưu tiên = Ảnh hưởng × Sửa được × An toàn**

| Thành phần | Cách tính |
|---|---|
| **Ảnh hưởng** | % lỗi vượt của điểm yếu trên tổng lỗi vượt. Lỗi vượt = số lỗi − số vật của nhóm × tỉ lệ lỗi chung, tức phần lỗi **nhiều hơn mức bình thường** |
| **Sửa được bằng thêm ảnh** (1–3) | 3: L1, L7 (thiếu mẫu, nhầm lớp) · 2: L2, L5, L6 · 1: L3, L4, L8 (giới hạn độ phân giải hoặc báo nhầm) |
| **An toàn** (1–3) | 3: pedestrian, lớp yếu · 2: car, xe lớn · 1: traffic light, traffic sign |

**Điều kiện loại** (điểm yếu bị loại thì ưu tiên = 0):

- ít hơn 30 lỗi;
- không vượt mức chung;
- pool không đủ ảnh, tức ít hơn 2 × 300 ảnh có nhóm lớp đó, ước tính từ dự đoán của model chứ không nhìn nhãn.

Hai điều kiện loại thêm áp dụng từ vòng 2, xem mục 6.1.

**Top xếp hạng trước vòng 1 (model M0):**

| # | Điểm yếu | Số lỗi | Tỉ lệ trong nhóm | Ảnh hưởng | Sửa được | An toàn | **Ưu tiên** |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | L1 Nhận nhầm lớp × xe lớn | 397 | 22,6% | 6,8% | 3 | 2 | **41** |
| 2 | L2 Hộp lệch × car | 3.878 | 12,8% | 9,4% | 2 | 2 | **38** |
| 3 | L4 Sót vì nhỏ × pedestrian | 774 | 18,9% | 7,1% | 1 | 3 | 21 |
| 4 | L5 Bị che × pedestrian | 305 | 7,4% | 2,8% | 2 | 3 | 17 |
| 5 | L5 Bị che × xe lớn | 294 | 16,8% | 4,2% | 2 | 2 | 17 |
| 6 | L3 Rất nhỏ × traffic sign | 1.926 | 18,5% | 15,9% | 1 | 1 | 16 |

Mọi điểm yếu thuộc **lớp yếu** đều bị loại vì pool không đủ ảnh. Pool 10.000 ảnh chỉ có khoảng 590 ảnh mà model thấy lớp yếu, ít hơn 600 ảnh cần cho một điểm yếu.

Bảng ưu tiên này là đầu vào của vòng lặp: mỗi vòng chọn 2 dòng đầu (theo quy tắc ở mục 6.1) làm điểm yếu cần sửa. Trước khi dùng nó cho phần chạy chính thức, nhóm chạy thử toàn bộ quy trình ở quy mô nhỏ.

---

## 5. Bước 3 · Chạy thử quy mô nhỏ: kiểm tra công thức trước khi chạy chính thức

### 5.1 Mục đích và cách làm

Trước khi thuê GPU chạy chính thức, nhóm chạy **toàn bộ quy trình** trên một bản thu nhỏ để trả lời hai câu hỏi:

1. Quy trình có chạy trọn vẹn trên dữ liệu thật không?
2. Công thức chọn điểm yếu và chọn ảnh có làm đúng ý đồ không?

| | Quy mô nhỏ |
|---|---|
| Dữ liệu | train 700 · test 300 · val 100 · pool 1.000 ảnh, bốc theo tầng **từ bên trong** các tập chính thức |
| Mỗi vòng | 100 ảnh mới (60 điểm yếu / 30 bất định / 10 ngẫu nhiên). M2 = 100 mới + 150 cũ; M1 = 100 mới |
| Máy | PC của nhóm, RTX 5050 8 GB, chạy trong Docker + Jupyter |
| Thời gian | M0 11 phút; 6 lượt fine-tune và chấm khoảng 10 phút |

Vì val chỉ có 100 ảnh, số liệu ở quy mô nhỏ **chỉ dùng để phát hiện vấn đề**, không dùng để kết luận M1 hay M2 tốt hơn.

### 5.2 Phiên bản đầu: quy trình chạy được nhưng vòng lặp chưa "học có chủ đích"

Quy trình chạy trọn vẹn. M0 đạt 37,4% mAP50 trên test. Sau 3 vòng, trên val 100 ảnh, M2 đạt 48,1 so với M0 45,4 và M1 43,3. Tuy vậy, số liệu từng vòng cho thấy 6 vấn đề:

| # | Vấn đề | Bằng chứng |
|---|---|---|
| 1 | **Chọn lại cùng một điểm yếu dù lỗi không giảm** | Quy tắc tự động chọn "L1 × xe lớn" ở cả 6 lượt (3 vòng × 2 nhánh). Lỗi này đi 62 → 48 → 60 → 54, gần như đứng yên |
| 2 | **Ảnh chọn ra không đúng loại lỗi** | Điểm của ảnh chỉ là tổng độ tin cậy các hộp thuộc nhóm. "L2 hộp lệch × car" thực chất chọn ảnh có nhiều xe hơi (20–23 vật/ảnh so với 18,4), không phải ảnh có hộp xe bị lệch |
| 3 | **Không biết ảnh chọn có trúng không** | Không có con số nào cho biết 60 ảnh "điểm yếu" có thật sự chứa điểm yếu |
| 4 | **Model bị "sốc" ngay khi fine-tune** | Cả hai nhánh tụt khoảng 2,5 điểm dưới M0 ở vòng 1 (test 37,4 → 34,9 và 35,5). Báo nhầm tăng 1.149 → 1.411 → 1.768. M1 đạt tốt nhất ở epoch 1–2 rồi xấu dần |
| 5 | **Xếp ưu tiên quá thô** | "Ảnh hưởng" chia ba theo thứ hạng, nên "L7 × pedestrian" chỉ 11 lỗi vẫn đồng hạng nhất với điểm yếu 60 lỗi |
| 6 | **Ngưỡng thành công đo sai chỗ** | Ngưỡng 2 và 4 cố định là "recall lớp yếu", trong khi điểm yếu thật sự được nhắm là xe lớn |

### 5.3 Sáu chỉnh sửa

| # | Chỉnh sửa | Chi tiết |
|---|---|---|
| 1 | **Mỗi vòng có phiếu phân tích, rồi mới chốt điểm yếu** | Phiếu gồm: điểm yếu vừa nhắm có giảm không; ảnh vừa chọn có trúng không; tác dụng phụ; bảng xếp hạng mới; đề xuất chốt |
| 2 | **Điểm ảnh riêng cho từng loại lỗi** (vẫn không nhìn nhãn) | L1: chỗ model đặt 2 hộp **khác lớp** lên cùng một vật (IoU ≥ 0,6), tức là đang phân vân. L5: hộp của nhóm bị hộp khác chồng lên (IoU ≥ 0,3). L6: chỉ tính ảnh đêm hoặc trời xấu. Các loại còn lại: tổng độ tin cậy hộp của nhóm |
| 3 | **Đo hệ số trúng sau khi mở nhãn** | Xem mục 6.0 |
| 4 | **Fine-tune nhẹ tay hơn** | lr0 0,0003 → 0,0001, warmup 1 → 2 epoch, khóa 10 lớp đầu. Áp dụng như nhau cho M1 và M2 |
| 5 | **Xếp ưu tiên lại** | Ảnh hưởng là số liên tục (% lỗi vượt). Tối thiểu 30 lỗi. "Đủ ảnh" chuyển thành điều kiện loại |
| 6 | **Ngưỡng 2 và 4 đo trên nhóm lớp được nhắm nhiều vòng nhất** | Giữ thêm một dòng lớp yếu để so với đợt trước |

### 5.4 Chạy lại quy mô nhỏ sau khi chỉnh sửa

M0 giữ nguyên. Mỗi vòng nhóm đọc phiếu phân tích rồi chốt 2 điểm yếu cho M2; M1 vẫn tự động.

![Quy mô nhỏ: trước và sau chỉnh sửa](img/thu_nho_truoc_sau.png)

| Chỉ số trên val 100 ảnh | M0 | M1 vòng 3 | **M2 vòng 3** |
|---|---:|---:|---:|
| mAP50, phiên bản đầu | 45,4 | 43,3 (−2,1) | 48,1 (+2,7) |
| **mAP50, sau chỉnh sửa** | 45,4 | 46,0 (+0,6) | **49,8 (+4,4\*)**, KTC [+1,2; +7,7] |
| AP50 xe lớn, sau chỉnh sửa | 30,4 | 33,1 (+2,7) | **41,5 (+11,1\*)** |
| Ngưỡng thành công đạt | | | **4/4** |

| Vòng | Điểm yếu nhóm chốt cho M2 | Hệ số trúng |
|---:|---|---|
| 1 | L2 hộp lệch × car; L1 nhầm lớp × xe lớn | ×0,7; ×2,9 |
| 2 | L1 nhầm lớp × xe lớn; L5 bị che × pedestrian | ×1,3; ×2,9 |
| 3 | L3 rất nhỏ × traffic sign; L4 nhỏ × pedestrian | ×1,4; ×3,4 |

**Ba điều học được từ lần chạy lại:**

1. **Hết sốc ở vòng 1.** Sau vòng 1, cả hai nhánh đều cao hơn M0 trên val (M2 47,9; M1 47,6), thay vì tụt 2,5 điểm như phiên bản đầu.
2. **Điểm "lệch khi lật ảnh" cho L2 không trúng** (×0,7, kém cả chọn bừa). Chạy chính thức nên quay lại điểm "tổng độ tin cậy" cho L2. Cách này trúng ×1,9–2,6 ở M1.
3. **L1 × xe lớn lại đứng yên** khi nhắm vòng thứ hai (hệ số trúng ×1,3; lỗi 62 → 54 → 55). Cần một quy tắc **tự loại** điểm yếu đã nhắm nhiều vòng mà không giảm.

### 5.5 Quyết định trước khi chạy chính thức

Nhóm quyết định chạy chính thức với phiên bản đã chỉnh sửa, và **viết sẵn quy tắc chốt điểm yếu** (mục 6.1). Mỗi vòng, nhóm chốt theo đúng quy tắc đó và ghi lý do vào một file riêng. Lý do:

- Ở quy mô nhỏ, cách chốt theo phiếu phân tích cho kết quả tốt hơn rõ rệt so với chọn tự động.
- Cố định quy tắc trước giúp cách chốt **lặp lại được**, không phụ thuộc cảm tính từng vòng.

Các chỉnh sửa và bộ quy tắc này được dùng nguyên vẹn trong vòng lặp chính thức ở mục 6.

---

## 6. Bước 4 · Vòng lặp chính thức

Mục này trả lời câu hỏi 2: vòng lặp có sửa đúng chỗ không. Mỗi vòng đi theo sơ đồ dưới: phân tích lỗi của model hiện tại trên test (hard example cấp vật), chốt 2 điểm yếu, chọn 1.000 ảnh từ pool (hard example cấp ảnh), đo hệ số trúng, rồi fine-tune.

![Một vòng lặp](img/so_do_vong_lap.png)

### 6.0 Công thức chọn ảnh và hệ số trúng

![Công thức chọn ảnh](img/so_do_chon_anh.png)

Mỗi vòng chọn **1.000 ảnh** (10% pool) từ phần pool còn lại. Công thức chỉ dùng **dự đoán của model**, không dùng nhãn:

| Phần | Số ảnh | Điểm của ảnh |
|---|---:|---|
| Điểm yếu 1 | 300 | Theo loại lỗi (bảng dưới) |
| Điểm yếu 2 | 300 | Theo loại lỗi |
| Bất định | 300 | Trung bình top-10 hộp của ½ × [entropy lớp + (1 − IoU giữa ảnh gốc và ảnh lật)] |
| Ngẫu nhiên | 100 | Bốc ngẫu nhiên |

Với mỗi phần, công thức lấy dư 4 lần số ảnh cần làm ứng viên. Sau đó nó lọc đa dạng bằng k-center trên đặc trưng ảnh và giới hạn mỗi tầng không quá 40%, để không dồn vào một kiểu ảnh.

| Loại lỗi của điểm yếu | Điểm của ảnh (không nhìn nhãn) |
|---|---|
| L1 nhận nhầm lớp | Tổng min(tin cậy) của các cặp hộp **khác lớp** chồng nhau (IoU ≥ 0,6), có một hộp thuộc nhóm |
| L5 bị che | Tổng tin cậy hộp của nhóm bị hộp khác chồng lên (IoU ≥ 0,3) |
| L6 điều kiện khó | Tổng tin cậy hộp của nhóm, chỉ ảnh đêm hoặc trời xấu |
| L2, L3, L4, L7 | Tổng tin cậy hộp của nhóm (tin cậy ≥ 0,05) |

**Hệ số trúng** đo xem ảnh chọn có đúng loại cần không. Nó được tính sau khi mở nhãn 1.000 ảnh vừa chọn:

> **Hệ số trúng** = (số lỗi đúng điểm yếu trên mỗi ảnh đã chọn) ÷ (số lỗi đó trên mỗi ảnh của test)
>
> Cả hai đều đếm bằng model vòng trước. ×1 nghĩa là không hơn chọn bừa; **≥ ×1,5 là trúng**.

Ví dụ ở vòng 1: trên test, M0 nhận nhầm lớp trung bình 0,13 xe lớn mỗi ảnh. Trong 300 ảnh chọn cho "L1 × xe lớn", con số này là 0,31 mỗi ảnh. Hệ số trúng là 0,31 / 0,13 = **×2,3**.

### 6.1 Quy tắc chốt điểm yếu cho M2

Bộ quy tắc này được viết sẵn từ bài học chạy thử, và áp dụng như nhau ở cả 3 vòng:

1. Chỉ xét điểm yếu có ưu tiên > 0, theo các điều kiện loại ở mục 4.4.
2. **Loại** điểm yếu đã nhắm từ 2 vòng trở lên mà lỗi chưa giảm ít nhất 5% so với lúc bắt đầu nhắm.
3. **Loại** điểm yếu vừa nhắm ở vòng trước mà hệ số trúng < ×1,5 và lỗi không giảm.
4. Nhóm lớp đang **tụt recall ≥ 1 điểm** so với M0 (trên test) được nhân ưu tiên × 1,5.
5. Chọn 2 điểm yếu có ưu tiên cao nhất, thuộc **2 nhóm lớp khác nhau**, và **tối đa 1 điểm yếu vật nhỏ** (L3 hoặc L4).

Mỗi vòng có một **phiếu phân tích** (bảng xếp hạng đầy đủ, lỗi đã nhắm có giảm không, hệ số trúng, tác dụng phụ) và một file **lý do chốt**. M1 không dùng các quy tắc 2–5: nó luôn lấy 2 điểm yếu có ưu tiên cao nhất.

### 6.2 Vòng 1 · model hiện tại: M0

| | Điểm yếu 1 | Điểm yếu 2 |
|---|---|---|
| **Nhóm chốt cho M2** | **L1 Nhận nhầm lớp × xe lớn** | **L2 Hộp lệch × car** |
| Lý do | 397 lỗi (22,6% số xe lớn), sửa được 3/3, ưu tiên 41, cao nhất | 3.878 lỗi, ảnh hưởng 9,4% tổng lỗi vượt, pool có 9.816 ảnh có car, ưu tiên 38 |
| Hệ số trúng M2 / M1 | ×2,3 / ×2,6 | ×2,7 / ×2,8 |

- **Ứng viên bị bỏ:**
  - L4 × pedestrian (ưu tiên 21): vật nhỏ, thêm ảnh ít tác dụng.
  - L5 × pedestrian và L5 × xe lớn (17).
  - Mọi điểm yếu thuộc lớp yếu: pool thiếu ảnh.
- M1 tự động chọn trùng hai điểm yếu này.

**Ảnh chọn có trúng không** (đếm sau khi mở nhãn, model M0):

| Phần | Ảnh | Lỗi/ảnh (test: 10,5) | L1 × xe lớn | L2 × car |
|---|---:|---:|---:|---:|
| Điểm yếu L1 × xe lớn | 300 | 12,8 | 0,31 / 0,13 (**×2,3**) | 1,08 / 1,29 (×0,8) |
| Điểm yếu L2 × car | 300 | 16,5 | 0,19 / 0,13 (×1,4) | 3,50 / 1,29 (**×2,7**) |
| Bất định | 300 | 15,6 | ×1,0 | ×0,9 |
| Ngẫu nhiên | 100 | 10,3 | ×0,8 | ×0,9 |

Mỗi phần chỉ trúng **đúng điểm yếu của nó**. Phần bất định và ngẫu nhiên ở mức khoảng ×1, đúng như mong đợi.

![Ví dụ ảnh do công thức chọn (không nhìn nhãn), vẽ lại sau khi mở nhãn. Hàng trên: phần "L1 × xe lớn" ở vòng 1, ảnh nhiều xe tải và xe buýt. Hàng dưới: phần "L4 × pedestrian" ở vòng 3, ảnh có hàng chục người đi bộ nhỏ ở xa.](img/du_lieu/anh_duoc_chon.jpg)

**Sau vòng 1, trên test:**

- Chính hai lỗi được nhắm chưa giảm: L1 × xe lớn 397 → 404 (+2%), L2 × car 3.878 → 4.003 (+3%).
- Lỗi sót vật nhỏ lại giảm: L3 −171, L4 −161.
- Báo nhầm tăng: L8 +294.
- mAP50 test (Ultralytics): M2 43,3 · M1 43,2.

### 6.3 Vòng 2 · model hiện tại: M2 vòng 1

| | Điểm yếu 1 | Điểm yếu 2 |
|---|---|---|
| **Nhóm chốt cho M2** | **L2 Hộp lệch × car** | **L1 Nhận nhầm lớp × xe lớn** |
| Lý do | ưu tiên 41 (4.003 lỗi, ảnh hưởng 10,1%) | ưu tiên 40 (404 lỗi) |
| Hệ số trúng M2 / M1 | ×2,2 / ×2,1 | ×2,0 / ×2,1 |

- Cả hai điểm yếu mới nhắm 1 vòng nên chưa bị quy tắc 2 loại. Vòng trước chúng đều trúng (≥ ×2,3) nên quy tắc 3 cũng không loại.
- Pedestrian bắt đầu tụt recall (49,2 → 47,5 trên test). Quy tắc 4 vì vậy nhân L4 × pedestrian lên 36, nhưng vẫn thấp hơn hai điểm yếu cũ.

**Sau vòng 2, trên test:**

- L2 × car 4.003 → 3.918 (−2%); L1 × xe lớn 404 → 405.
- Tác dụng phụ: L1 −18, L2 −88, L5 −29, nhưng L3 +90 và L8 +208.
- Lớp yếu tụt recall 27,1 → 25,9.
- mAP50 test: M2 43,3 · M1 42,9.

### 6.4 Vòng 3 · model hiện tại: M2 vòng 2

| | Điểm yếu 1 | Điểm yếu 2 |
|---|---|---|
| **Nhóm chốt cho M2** | **L4 Sót vì nhỏ × pedestrian** | **L5 Sót vì bị che × xe lớn** |
| Lý do | ưu tiên 23 (800 lỗi), an toàn 3/3; vật nhỏ nên kỳ vọng thấp | ưu tiên 15 (270 lỗi) |
| Hệ số trúng M2 | **×3,0** | ×2,7 |

- **Quy tắc tự loại đã chạy đúng.** L1 × xe lớn (397 → 405) và L2 × car (3.878 → 3.918) đã nhắm 2 vòng mà lỗi không giảm, nên bị loại.
- **Ứng viên bị bỏ:**
  - L5 × pedestrian (18): trùng nhóm lớp với điểm yếu đã chọn.
  - L3 × traffic sign (16): đã có 1 điểm yếu vật nhỏ.
- M1 không có quy tắc này nên vẫn chọn lại L1 × xe lớn và L2 × car. Hệ số trúng của M1 giảm dần, còn ×1,9 và ×2,0.

**Sau vòng 3, trên test:**

- Hai điểm yếu vừa nhắm cũng chưa giảm: L4 × pedestrian 800 → 811, L5 × xe lớn 270 → 277.
- Phần giảm chủ yếu nằm ở nhóm car, so với M0: L4 × car 2.152 → 2.022, L5 × car 1.074 → 1.011.
- Báo nhầm L8 quay về mức M0 (11.107 so với 11.114).
- mAP50 test: **M2 43,6** · M1 43,3.

### 6.5 Tổng hợp 3 vòng

**Ảnh mới chọn mỗi vòng** (đếm sau khi mở nhãn):

| Vòng | Nhánh | Điểm yếu | Hệ số trúng | Vật | Lớp yếu | Truck + bus | Pedestrian | Ảnh đêm | Ảnh đông | Ảnh fine-tune |
|----:|-----|------------------------|----------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| 1 | M2 | L1 × xe lớn; L2 × car (nhóm chốt) | ×2,3; ×2,7 | 23.828 | 351 | 964 | 2.239 | 202 | 393 | 2.500 |
| 1 | M1 | L1 × xe lớn; L2 × car (tự động) | ×2,6; ×2,8 | 23.569 | 335 | 1.109 | 2.300 | 199 | 387 | 1.000 |
| 2 | M2 | L2 × car; L1 × xe lớn (nhóm chốt) | ×2,2; ×2,0 | 22.352 | 316 | 846 | 2.119 | 257 | 342 | 2.500 |
| 2 | M1 | L1 × xe lớn; L2 × car (tự động) | ×2,1; ×2,1 | 22.233 | 315 | 968 | 2.067 | 233 | 319 | 1.000 |
| 3 | M2 | L4 × pedestrian; L5 × xe lớn (nhóm chốt) | ×3,0; ×2,7 | 19.732 | 383 | 924 | 2.877 | 275 | 248 | 2.500 |
| 3 | M1 | L1 × xe lớn; L2 × car (tự động) | ×1,9; ×2,0 | 21.645 | 318 | 865 | 1.927 | 294 | 318 | 1.000 |

So sánh: 1.000 ảnh bốc ngẫu nhiên từ pool có trung bình 18.384 vật, khoảng 209 vật lớp yếu, 583 truck + bus và 400 ảnh đêm.

![Hệ số trúng](img/he_so_trung.png)

**mAP50 trên test qua các vòng** (cách chấm của Ultralytics, dùng để chọn checkpoint):

| Nhánh | M0 | Vòng 1 | Vòng 2 | Vòng 3 |
|---|---:|---:|---:|---:|
| M2 | 42,6 | 43,3 | 43,3 | **43,6** |
| M1 | 42,6 | 43,2 | 42,9 | 43,3 |

**Nhận xét về vòng lặp:**

1. **Chọn ảnh luôn trúng.** Mọi phần ảnh nhắm điểm yếu đạt từ ×1,9 đến ×3,0, đều vượt ngưỡng ×1,5. Công thức điểm riêng cho từng loại lỗi đã làm đúng việc.
2. **Trúng ảnh nhưng lỗi được nhắm chưa giảm.** Ở quy mô này, mỗi vòng thêm 1.000 ảnh (khoảng 14% số ảnh train) với lr nhỏ. Mức đó đủ để model tốt lên chung, nhưng chưa đủ để kéo một lỗi cụ thể xuống. Phần giảm rõ nhất lại là lỗi sót vật (L4, L5) ở nhóm car, nhóm có nhiều vật nhất.
3. **Quy tắc tự loại giúp M2 không lặp lại vô ích.** M1 chọn L1 × xe lớn và L2 × car cả 3 vòng, hệ số trúng giảm dần (×2,8 → ×2,0), và M1 vẫn thấp hơn M2 ở mọi vòng.
4. **Ảnh chọn ít ảnh đêm hơn ngẫu nhiên** (200–294 so với khoảng 400 trên 1.000 ảnh). Thiên lệch này đã thấy ở đợt trước và vẫn còn.

---

## 7. Bước 5 · Chấm cuối

Mục 6 cho thấy cải thiện lan rộng ra nhiều lớp thay vì tập trung ở lỗi được nhắm. Vì vậy câu trả lời cuối cùng phải dựa trên chất lượng tổng thể, đo trên tập chưa từng dùng để quyết định. Mục này trả lời câu hỏi 1 (ôn ảnh cũ có cần không) và câu hỏi 3 (có hơn M0 không).

Mọi model (M0, M1 và M2 ở 3 vòng) được chấm cùng một cách trên **val 1.000 ảnh niêm phong** và trên **val đầy đủ 10.000 ảnh**. Không quyết định nào trong Bước 2–4 dùng tới val.

### 7.1 Val 1.000 ảnh (niêm phong)

(±x) = chênh lệch so với M0, \* = có ý nghĩa.

| Chỉ số | M0 | M1 r1 | M2 r1 | M1 r2 | M2 r2 | M1 r3 | **M2 r3** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **mAP50 tổng (9 lớp)** | 50,0 | 50,1 (+0,2) | 50,4 (+0,5) | 48,6 (−1,4) | 50,2 (+0,2) | 49,3 (−0,7) | **51,1 (+1,1\*)** |
| mAP50 lớp yếu | 33,3 | 33,1 | 33,9 | 28,9 (−4,4) | 32,9 | 30,7 (−2,5) | 35,1 (+1,8) |
| mAP50 xe lớn | 48,9 | 49,7 | 49,2 | 49,0 | 49,6 | 49,1 | 50,0 (+1,1) |
| Precision@0,25 | 68,7 | 69,3\* | 68,8 | 69,3\* | 68,1\* | 69,7 (+1,0\*) | 68,9 (+0,3) |
| Recall@0,25 | 63,5 | 63,0\* | 64,2\* | 63,1\* | 64,0\* | 63,0 (−0,4\*) | 64,1 (+0,7\*) |
| Recall vật nhỏ < 32 px | 49,1 | 48,5\* | 50,1\* | 48,4\* | 49,6\* | 48,4 (−0,6\*) | 49,7 (+0,7\*) |
| mAP50 ảnh đêm | 52,8 | 52,5 | 53,1 | 50,1 (−2,7) | 52,9 | 51,2 (−1,6) | 53,3 (+0,5) |
| Recall xe lớn | 46,9 | 47,8 | 48,4 | 47,4 | 48,3 | 45,9 | 47,9 (+1,0) |
| Recall lớp yếu | 34,7 | 31,1 | 32,4 | 30,1 | 35,2 | 33,3 | 33,3 (−1,4) |
| AP50 pedestrian | 56,9 | 56,9 | 56,8 | 56,9 | 57,6 | 57,4 | 57,9 (+1,0\*) |
| AP50 rider | 32,6 | 33,2 | 36,0\* | 31,5 | 37,9\* | 31,4 | 35,5 (+2,9) |
| AP50 car | 76,1 | 76,1 | 76,4 | 76,1 | 76,4\* | 76,3 | 76,4 (+0,3) |
| AP50 truck | 47,9 | 49,0 | 49,4 | 49,3 | 49,9\* | 48,3 | 50,1 (+2,3\*) |
| AP50 bus | 50,0 | 50,5 | 48,9 | 48,8 | 49,3 | 49,9 | 49,9 (−0,2) |
| AP50 motorcycle | 29,3 | 29,2 | 28,8 | **19,3 (−9,9\*)** | 22,4 (−6,8\*) | 24,8 | 31,8 (+2,5) |
| AP50 bicycle | 38,0 | 36,9 | 37,0 | 35,9 | 38,4 | 36,0 | 38,0 (0,0) |
| AP50 traffic light | 57,3 | 57,3 | 58,3\* | 57,4 | 57,5 | 57,4 | 57,7 (+0,4) |
| AP50 traffic sign | 61,5 | 62,0\* | 62,4\* | 62,1\* | 61,9 | 62,1\* | 62,3 (+0,8\*) |

*r1, r2, r3 = vòng 1, 2, 3.* Khoảng tin cậy 95% của M2 vòng 3 so với M0 về mAP50 tổng: **[+0,0; +2,3]**.

### 7.2 Val đầy đủ 10.000 ảnh

| Chỉ số | M0 | M1 r1 | M2 r1 | M1 r2 | M2 r2 | M1 r3 | **M2 r3** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **mAP50 tổng (9 lớp)** | 48,8 | 48,8 (+0,1) | 49,2 (+0,5\*) | 48,3 (−0,4\*) | 49,2 (+0,4\*) | 49,2 (+0,4\*) | **49,5 (+0,7\*)** |
| mAP50 lớp yếu | 31,3 | 31,1 | 32,0 | 29,9 (−1,4\*) | 31,8 | 31,9 | 32,1 (+0,8) |
| mAP50 xe lớn | 46,9 | 47,6\* | 47,5\* | 46,8 | 47,1 | 47,3 | 48,0 (+1,1\*) |
| Precision@0,25 | 69,1 | 69,5\* | 68,8\* | 69,6\* | 68,7\* | 70,0 (+1,0\*) | 69,2 (+0,1) |
| Recall@0,25 | 63,5 | 63,1\* | 64,1\* | 63,1\* | 64,2\* | 63,0 (−0,5\*) | 64,0 (+0,5\*) |
| Recall vật nhỏ < 32 px | 49,5 | 48,8\* | 50,2\* | 48,8\* | 50,2\* | 48,7 (−0,7\*) | 49,8 (+0,3\*) |
| mAP50 ảnh đêm | 45,3 | 45,6 | 45,8 | 45,0 | 45,8 | 45,7 | 46,0 (+0,7) |
| Recall xe lớn | 46,5 | 46,9 | 46,5 | 46,3 | 47,1\* | 45,3 (−1,2\*) | 47,3 (+0,9\*) |
| Recall pedestrian | 50,5 | 48,7\* | 49,1\* | 48,8\* | 49,9\* | 48,3 (−2,1\*) | 49,2 (−1,3\*) |
| Recall lớp yếu | 30,7 | 29,3\* | 30,6 | 29,7 | 30,9 | 31,2 | 31,5 (+0,8) |
| AP50 pedestrian | 55,8 | 55,6 | 55,9 | 55,8 | 56,5\* | 56,1 | 56,7 (+0,9\*) |
| AP50 rider | 30,9 | 30,2 | 31,6 | 30,0 | 32,5\* | 31,7 | 32,1 (+1,2) |
| AP50 car | 76,3 | 76,3 | 76,5\* | 76,4 | 76,6\* | 76,4\* | 76,6 (+0,3\*) |
| AP50 truck | 48,8 | 48,4 | 48,9 | 48,7 | 49,3 | 48,7 | 49,8 (+1,0\*) |
| AP50 bus | 45,0 | 46,8\* | 46,1\* | 44,8 | 45,0 | 45,9\* | 46,2 (+1,1\*) |
| AP50 motorcycle | 28,4 | 29,0 | 29,0 | 25,3 (−3,2\*) | 27,5 | 28,5 | 28,4 (−0,1) |
| AP50 bicycle | 34,5 | 34,1 | 35,3 | 34,5 | 35,5 | 35,4 | 35,8 (+1,3\*) |
| AP50 traffic light | 58,1 | 58,1 | 58,6\* | 58,5\* | 58,3 | 58,5\* | 58,4 (+0,3) |
| AP50 traffic sign | 60,9 | 61,1\* | 61,3\* | 61,1\* | 61,2\* | 61,3\* | 61,5 (+0,6\*) |

![mAP50 qua các vòng](img/map50_qua_vong.png)

![AP50 theo nhóm so với M0](img/ap_nhom_so_voi_m0.png)

![Hai ảnh val mà M2 vòng 3 tìm thêm nhiều vật nhất so với M0, không tăng báo nhầm. Xanh: tìm đúng; đỏ nét đứt: bị sót; vàng: báo nhầm. Đây là ví dụ chọn lọc để minh họa, kết luận chung dựa trên bảng số.](img/du_lieu/m0_vs_m2.jpg)

**Đọc bảng:**

- **M2 vòng 3 là model tốt nhất trên cả hai tập.** Trên val đầy đủ, M2 hơn M0 có ý nghĩa ở mAP tổng và ở 4 trong 6 nhóm lớp: xe lớn, car, pedestrian, traffic sign.
- **M2 không vòng nào thấp hơn M0.** M1 vòng 2 là điểm xấu nhất: mAP50 −1,4 trên val, −0,4\* trên val đầy đủ. Xe máy tụt mạnh: −9,9\* trên val, −3,2\* trên val đầy đủ. Đây là dấu hiệu **quên** khi chỉ học 1.000 ảnh mới. M2 ôn ảnh cũ nên không bị như vậy.
- Ở cùng vòng 2, M2 cũng tụt AP xe máy trên val (−6,8\*), nhưng hồi lại ở vòng 3 (+2,5). Trên val đầy đủ, xe máy của M2 không tụt có ý nghĩa ở vòng nào.
- **Recall pedestrian tụt ở cả hai nhánh** (M2 −1,3\*, M1 −2,1\* trên val đầy đủ), dù AP pedestrian của M2 vẫn tăng +0,9\*. Model xếp hạng người tốt hơn, nhưng ở ngưỡng 0,25 thì bỏ sót nhiều hơn một chút.

### 7.3 Precision và recall

![Precision và recall](img/precision_recall.png)

- Hai nhánh đi **hai hướng ngược nhau**:
  - **M2 đẩy recall lên** (tìm được nhiều vật hơn, +0,5\*), precision gần như giữ nguyên (+0,1).
  - **M1 đẩy precision lên** (+1,0\*), nhưng sót nhiều vật hơn (recall −0,5\*).
- Chỉ số mAP50 tính trên mọi ngưỡng tin cậy, nên phản ánh cả hai mặt. Theo mAP50, M2 tốt hơn.
- Với bài toán xe tự lái, **bỏ sót vật nguy hiểm hơn báo nhầm**, nên hướng của M2 phù hợp hơn.

### 7.4 Tám loại lỗi trên val đầy đủ

| Loại lỗi | M0 | M1 vòng 3 | M2 vòng 3 | M2 − M0 |
|---|---:|---:|---:|---:|
| L1 Nhận nhầm lớp | 2.522 | 2.444 | 2.462 | −60 (−2,4%) |
| L2 Hộp lệch | 20.179 | 20.181 | 20.213 | +34 (+0,2%) |
| L3 Sót vì rất nhỏ | 18.051 | 18.599 | 18.274 | +223 (+1,2%) |
| L4 Sót vì nhỏ | 17.761 | 17.976 | 17.102 | **−659 (−3,7%)** |
| L5 Sót vì bị che / cắt mép | 6.848 | 7.012 | 6.572 | **−276 (−4,0%)** |
| L6 Sót vì điều kiện khó | 1.364 | 1.384 | 1.234 | **−130 (−9,5%)** |
| L7 Sót vật rõ | 982 | 1.023 | 956 | −26 (−2,6%) |
| L8 Báo vật không có | 37.910 | 35.562 | 38.101 | +191 (+0,5%) |
| **Tìm đúng** | 117.795 | 116.883 | 118.689 | **+894** |

![Số lỗi từng loại so với M0](img/loi_so_voi_m0.png)

- **M2 giảm sót vật ở 5/7 loại** và tìm đúng thêm 894 vật, đổi lại báo nhầm tăng 0,5%.
- **M1 giảm báo nhầm 6,2%**, nhưng sót nhiều hơn ở mọi loại L3–L7.
- Hai lỗi M2 nhắm ở vòng 1–2 (L1, L2) gần như đứng yên. Hai loại nhắm ở vòng 3 (L4, L5) giảm 3,7–4,0%. Như mục 6.4 đã chỉ ra, phần giảm này lan ra nhiều nhóm, nhiều nhất là car, chứ không dồn vào đúng nhóm được nhắm.

### 7.5 Đối chiếu ngưỡng thành công (val 1.000 ảnh)

Ngưỡng được chốt **trước khi chạy**. Nhóm lớp được M2 nhắm nhiều lượt nhất là **xe lớn** (3 lượt: L1 ở vòng 1 và 2, L5 ở vòng 3).

| # | Ngưỡng | Kết quả | Đạt? |
|---|---|---|---|
| 1 | M2 cuối > M0 về mAP50 tổng, khoảng tin cậy không chứa 0 | +1,1, KTC [+0,0; +2,3]. Trên val đầy đủ: +0,7\* | **Đạt** (sát biên) |
| 2 | Nhóm xe lớn: recall M2 − M0 ≥ +3 điểm | recall +1,0; AP +1,1 | **Chưa đạt** |
| 3 | M2 hơn M1 về mAP50 tổng | +1,8 | **Đạt** |
| 4 | Nhóm xe lớn: recall M2 không kém M1 quá 1 điểm | M2 hơn M1 2,0 điểm | **Đạt** |

Đối chiếu với đợt trước: recall lớp yếu của M2 so với M0 là −1,4 trên val 1.000 ảnh và +0,8 trên val đầy đủ.

### 7.6 Vì sao chấm trên cả hai tập val

Nhóm quyết định chấm trên cả val 1.000 ảnh và val đầy đủ 10.000 ảnh, vì:

- **val 1.000 ảnh** là tập niêm phong đã chốt trong kế hoạch, theo đúng tỉ lệ 7:3:1. Ngưỡng thành công được đo trên tập này.
- Nhưng tập này **nhỏ với các lớp hiếm**: chỉ 50 xe máy, khoảng tin cậy AP lớp yếu rộng cỡ ±8 điểm.
- **val đầy đủ** gấp 10 lần nên kết luận chắc hơn, và không tốn công gán nhãn.

Hai tập cho **cùng một kết luận**: M2 vòng 3 tốt nhất, M2 hơn M0 có ý nghĩa, M1 vòng 2 tụt. Trên tập lớn, các chênh lệch nhỏ hơn (+0,7 so với +1,1) nhưng nhiều chênh lệch có ý nghĩa hơn. Như vậy val 1.000 ảnh hơi phóng đại độ lớn, nhưng không đổi chiều kết quả.

---

## 8. Kết luận

Phần này gom kết quả của Bước 4 và Bước 5 để trả lời ba câu hỏi đã đặt ở mục 1.3, rồi đặt chúng cạnh các đợt trước.

### 8.1 Trả lời câu hỏi của đợt cuối

> **Ôn ảnh cũ có cần không?**

**Có.** Cùng cách chọn ảnh, cùng số vòng:

- M2 (60% ảnh cũ + 40% ảnh mới) hơn M1 (chỉ ảnh mới) **1,8 điểm mAP50** trên val.
- M2 không vòng nào tụt dưới M0. M1 tụt ở vòng 2 và mất gần 10 điểm AP xe máy.

Đây cũng là lời giải cho vấn đề "fine-tune xong kém hơn M0" của đợt đầu tiên.

> **Vòng lặp có sửa đúng chỗ không?**

**Một nửa.**

- Bước **chọn ảnh** làm đúng: ảnh chọn chứa lỗi đúng loại nhiều gấp 2–3 lần, không cần nhìn nhãn.
- Bước **học** chưa đủ mạnh để giảm chính lỗi được nhắm. Thêm 1.000 ảnh mỗi vòng với lr nhỏ làm model tốt lên **trên diện rộng** (5/7 loại sót vật giảm, 4/6 nhóm lớp tăng có ý nghĩa), nhưng L1 × xe lớn và L2 × car gần như không đổi sau 2 vòng.
- Quy tắc tự loại đã nhận ra điều đó và chuyển hướng ở vòng 3.

> **Có hơn model gốc không?**

**Có.** M2 cuối hơn M0 **+1,1** mAP50 trên val niêm phong và **+0,7\*** trên toàn bộ 10.000 ảnh val. Ở 4/6 nhóm lớp, M2 tăng có ý nghĩa.

### 8.2 So với các đợt trước

| | Đợt đầu | Đợt trước | **Đợt cuối** |
|---|---|---|---|
| Chia dữ liệu | Ngẫu nhiên | 27 tầng | 27 tầng, tỉ lệ 7:3:1 + pool 10 |
| "Điểm yếu" là gì | Ảnh có nhiều lỗi (dùng nhãn) | Nhóm lớp | **Loại lỗi × nhóm lớp**, 8 loại lỗi đo được |
| Chọn ảnh | Dùng nhãn, một lần | Không dùng nhãn, 3 vòng | Không dùng nhãn, 3 vòng, **điểm riêng theo loại lỗi**, đo hệ số trúng |
| Chốt điểm yếu | – | Người chọn | **Phiếu phân tích + quy tắc viết sẵn**, có tự loại |
| Fine-tune | Chỉ ca khó → kém hơn M0 | Toàn bộ dữ liệu đã có | **So sánh trực tiếp:** chỉ ca khó (M1) và ôn 60% cũ (M2) |
| Kết quả so với M0 | −1,0 mAP50 | +2,7 mAP50 (test) | **+1,1 (val), +0,7\* (val đầy đủ)** |

Mức tăng so với M0 của đợt cuối nhỏ hơn đợt trước, vì hai lý do:

- M0 của đợt cuối mạnh hơn (7.000 ảnh train so với 3.000 ảnh).
- Mỗi vòng fine-tune nhẹ tay hơn (lr nhỏ, khóa backbone) để tránh sốc.

### 8.3 Bài học

1. **Ôn bài cũ là điều kiện bắt buộc** khi fine-tune nhiều vòng. Chỉ học ca khó thì model quên lớp hiếm.
2. **Chạy thử ở quy mô nhỏ rất đáng làm.** Nó phát hiện 6 vấn đề trước khi tốn tiền GPU, trong đó có hai lỗi lớn: ảnh chọn không đúng loại lỗi, và model bị sốc ở vòng 1.
3. **Cần đo hệ số trúng ở mỗi vòng.** Không có con số này thì không biết vòng lặp hỏng ở khâu chọn ảnh hay khâu học. Ở đợt cuối, nó cho thấy khâu chọn ảnh đã tốt, phần cần cải thiện là khâu học.
4. **Không phải điểm yếu nào cũng sửa được bằng thêm ảnh.** Vật nhỏ (L3, L4) và báo nhầm (L8) chiếm gần 70% tổng lỗi. Phần lớn chúng cần cách khác, như độ phân giải cao hơn hoặc ngưỡng tin cậy riêng cho từng lớp.

### 8.4 Hạn chế

1. **Mỗi nhánh chỉ train một lần** (một seed). Chênh lệch M2 − M0 cỡ 1 điểm có thể thay đổi ở seed khác. Cận dưới khoảng tin cậy trên val 1.000 ảnh đúng bằng 0.
2. **M2 học nhiều bước hơn M1.** M2 fine-tune trên 2.500 ảnh, M1 trên 1.000 ảnh, cùng 12 epoch, nên M2 được cập nhật trọng số gấp 2,5 lần. Một phần lợi thế của M2 có thể đến từ việc học nhiều hơn, không chỉ từ việc ôn ảnh cũ.
3. **Lỗi được nhắm đo trên test**, cũng là tập chọn checkpoint mỗi vòng, nên phiếu phân tích không hoàn toàn độc lập. Đây là lý do kết luận cuối chỉ dựa trên val.
4. **Lớp yếu chưa được thử trực tiếp.** Pool không đủ ảnh lớp yếu (dưới 600 ảnh), nên mọi điểm yếu lớp yếu đều bị loại.
5. **Gán nhãn là mô phỏng.** Nhãn pool có sẵn, chỉ "mở" khi ảnh được chọn. Thực tế còn tốn công và có sai sót khi gán nhãn.

### 8.5 Hướng tiếp theo

- **Học mạnh hơn cho đúng điểm yếu:** tăng số ảnh mới mỗi vòng hoặc số epoch, hoặc đặt trọng số cao hơn cho vật thuộc điểm yếu khi tính loss. Mục tiêu là khâu học bắt kịp khâu chọn ảnh.
- **Kiểm tra công bằng số bước học:** chạy thêm một nhánh M1 với cùng số bước cập nhật như M2, để tách tác dụng của "ôn ảnh cũ" khỏi "học nhiều hơn".
- **Pool lớn hơn cho lớp yếu:** dùng toàn bộ ảnh train còn lại làm pool, để có đủ ảnh lớp yếu.
- **Vật nhỏ:** train ở 1280 px hoặc cắt ảnh thành ô khi dự đoán (đợt trước đã thấy cắt ô tăng recall vật < 16 px rất mạnh).
- **Chạy lại với 2–3 seed** để có khoảng tin cậy cho cả độ ngẫu nhiên của quá trình train.

---

## Phụ lục A · Số ảnh từng tầng

| Thời điểm · thời tiết | Mật độ | Kho train | % | train | test | pool | Kho val | % | val |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ngày · tốt | thưa | 4.446 | 6,36% | 446 | 191 | 636 | 610 | 6,10% | 61 |
| Ngày · tốt | vừa | 13.551 | 19,40% | 1.358 | 582 | 1.940 | 1.969 | 19,69% | 197 |
| Ngày · tốt | đông | 6.272 | 8,98% | 628 | 269 | 898 | 863 | 8,63% | 86 |
| Ngày · xấu | thưa | 1.193 | 1,71% | 120 | 51 | 171 | 181 | 1,81% | 18 |
| Ngày · xấu | vừa | 3.012 | 4,31% | 302 | 129 | 431 | 455 | 4,55% | 45 |
| Ngày · xấu | đông | 1.241 | 1,78% | 124 | 53 | 178 | 188 | 1,88% | 19 |
| Ngày · không rõ | thưa | 1.500 | 2,15% | 150 | 64 | 215 | 201 | 2,01% | 20 |
| Ngày · không rõ | vừa | 3.656 | 5,23% | 366 | 157 | 523 | 512 | 5,12% | 51 |
| Ngày · không rõ | đông | 1.994 | 2,85% | 200 | 86 | 285 | 314 | 3,14% | 31 |
| Đêm · tốt | thưa | 6.338 | 9,07% | 635 | 272 | 907 | 912 | 9,12% | 91 |
| Đêm · tốt | vừa | 13.402 | 19,18% | 1.343 | 576 | 1.918 | 1.899 | 18,99% | 190 |
| Đêm · tốt | đông | 3.265 | 4,67% | 327 | 140 | 467 | 486 | 4,86% | 49 |
| Đêm · xấu | thưa | 1.145 | 1,64% | 115 | 49 | 164 | 145 | 1,45% | 15 |
| Đêm · xấu | vừa | 2.864 | 4,10% | 287 | 123 | 410 | 347 | 3,47% | 35 |
| Đêm · xấu | đông | 515 | 0,74% | 52 | 22 | 74 | 74 | 0,74% | 7 |
| Đêm · không rõ | thưa | 222 | 0,32% | 22 | 10 | 32 | 31 | 0,31% | 3 |
| Đêm · không rõ | vừa | 189 | 0,27% | 19 | 8 | 27 | 25 | 0,25% | 3 |
| Đêm · không rõ | đông | 31 | 0,04% | 3 | 1 | 5 | 10 | 0,10% | 1 |
| Bình minh/hoàng hôn · tốt | thưa | 729 | 1,04% | 73 | 31 | 104 | 123 | 1,23% | 12 |
| Bình minh/hoàng hôn · tốt | vừa | 2.130 | 3,05% | 213 | 92 | 305 | 326 | 3,26% | 33 |
| Bình minh/hoàng hôn · tốt | đông | 862 | 1,23% | 86 | 37 | 124 | 135 | 1,35% | 13 |
| Bình minh/hoàng hôn · xấu | thưa | 142 | 0,20% | 14 | 6 | 20 | 22 | 0,22% | 2 |
| Bình minh/hoàng hôn · xấu | vừa | 453 | 0,65% | 45 | 20 | 65 | 68 | 0,68% | 7 |
| Bình minh/hoàng hôn · xấu | đông | 184 | 0,26% | 18 | 8 | 26 | 40 | 0,40% | 4 |
| Bình minh/hoàng hôn · không rõ | thưa | 85 | 0,12% | 9 | 4 | 12 | 17 | 0,17% | 2 |
| Bình minh/hoàng hôn · không rõ | vừa | 275 | 0,39% | 28 | 12 | 39 | 29 | 0,29% | 3 |
| Bình minh/hoàng hôn · không rõ | đông | 167 | 0,24% | 17 | 7 | 24 | 18 | 0,18% | 2 |
| **Tổng** | | **69.863** | | **7.000** | **3.000** | **10.000** | **10.000** | | **1.000** |

## Phụ lục B · Thời gian chạy

| Bước | Thời gian |
|---|---:|
| M0 (60 epoch) | 44 phút |
| Vòng 1: phân tích, chọn ảnh, fine-tune M2 và M1 | 12 phút |
| Vòng 2 | 15 phút |
| Vòng 3 | 15 phút |
| Chấm cuối: dự đoán trên val và val đầy đủ | 17 phút |
| Chấm cuối: bootstrap trên val đầy đủ và đóng gói kết quả | 62 phút |
| **Tổng** | **khoảng 2 giờ 47 phút** |

- Mỗi lượt fine-tune mất 4–6 phút.
- Chọn 1.000 ảnh mất 35–40 giây. Riêng M1 ở vòng 2 và 3 mất 160–200 giây.
- Bootstrap trên val đầy đủ chạy trên 1 nhân CPU nên là bước chậm nhất.

## Phụ lục C · File kết quả

| File | Nội dung |
|---|---|
| `KET_QUA.md` | Mọi bảng chấm cuối (val, val đầy đủ, 8 loại lỗi, ngưỡng thành công) |
| `PHAN_TICH_VONG_1–3.md` | Phiếu phân tích trước mỗi vòng: xếp hạng điểm yếu, lỗi đã nhắm có giảm không, hệ số trúng, tác dụng phụ |
| `LY_DO_CHOT_VONG_1–3.md` | Lý do nhóm chốt 2 điểm yếu mỗi vòng và các ứng viên bị bỏ |
| `NHAT_KY.md`, `chay.log` | Nhật ký chạy từng bước |
| `loi_*.md/json` | Bảng 8 loại lỗi của từng model trên test |
| `cham_val_cuoi.md`, `cham_val_full_cuoi.md` | Chấm cuối kèm khoảng tin cậy |
| Model | M0 và 6 model vòng lặp (`best.pt`, `last.pt`, `results.csv`, ảnh huấn luyện) |
| `img/ve_bieu_do.py` | Script vẽ mọi biểu đồ và sơ đồ trong báo cáo này |
