# M35 · Hard Example Fine-Tuning: Active learning theo điểm yếu trên BDD100K – Báo cáo

**Nhóm:** Vạn sự tùy duyên · **Cập nhật:** 09/12/2026 · **Trạng thái:** đã xong Bước 0–9. Targeted đạt cả 4 ngưỡng thành công trên test và holdout. Bước 9: cắt ô khi dự đoán thêm +4,2 mAP50, giả lập đêm không có tác dụng.

---

## Tóm tắt

- **Câu hỏi của dự án:** nếu mỗi vòng ta biết model đang yếu ở đâu rồi chọn đúng ảnh để gán nhãn cho điểm yếu đó, model có tốt lên nhanh hơn chọn ảnh ngẫu nhiên không, và tiết kiệm được bao nhiêu công gán nhãn?
- **Đợt trước để lại 3 bài học:** chia dữ liệu ngẫu nhiên nên lớp yếu gần như không có ảnh để học; fine-tune một lần bị "quên"; Hard subset chọn bằng lỗi của M0 nên thiên vị.
- **Bản này thay đổi 5 điểm so với đợt trước:** khảo sát kho trước khi chia; chia theo tầng; pool lớn hơn (20.000 ảnh); active learning 3 vòng, chọn ảnh **khi chưa biết nhãn**; test theo tình huống, chốt trước, kèm holdout niêm phong.
- **Đã làm:** khảo sát 79.863 ảnh có nhãn; chia 5 tập theo 27 tầng, tỉ lệ các nhóm khớp kho tới khoảng 0,1 điểm %; chốt 16 lát cắt test; chuyển nhãn sang YOLO và giấu nhãn 20.000 ảnh pool; train M0 tới hội tụ (dev mAP50 47,3%); chạy 3 vòng active learning cho 3 nhánh; xác nhận một lần trên holdout; thử thêm giả lập đêm và cắt ô (Bước 9).
- **Kết quả chính sau 3 vòng, xác nhận trên holdout niêm phong (5.000 ảnh):** chọn ảnh theo điểm yếu, **không nhìn nhãn** (Targeted), cho mAP50 48,9%, so với 46,6% của Random và 45,6% của M0. mAP50 lớp yếu 33,7%, so với 29,7% của Random. Recall lớp yếu hơn Random +5,4 điểm [+3,5; +7,7]. Cả 4 ngưỡng thành công đều đạt trên test và holdout. Chỉ sau 1 vòng (thêm 500 ảnh), Targeted đã vượt Random sau 3 vòng (thêm 1.500 ảnh).
- **Bước 9 (thử thêm, trên test):** cắt ảnh thành 4 ô khi dự đoán nâng mAP50 của Targeted từ 47,0% lên **51,2%** [+3,4; +5,0], recall vật < 16 px từ 31% lên 52%, đổi lại dự đoán chậm khoảng 5 lần và nhiều dự đoán sai hơn. Giả lập ảnh đêm khi train **không có tác dụng** (−0,2 so với đối chứng, không có ý nghĩa thống kê).
- **Phát hiện khi khảo sát:** xe máy chỉ chiếm 0,23% số vật. Base 3.000 ảnh chỉ có 132 xe máy, trong khi pool 20.000 ảnh có 918. Đây là "nguyên liệu" để vòng lặp bù lớp yếu.

---

## 1. Bài toán và ý tưởng

### 1.1 Đợt trước dạy ta điều gì

| Phát hiện đợt trước | Số liệu | Hệ quả cho bản này |
|---|---|---|
| Vật nhỏ là nút thắt | 78% vật bị sót < 32 px | Train ở 960 px thay vì 640 px |
| Lớp yếu gần như không có dữ liệu | Recall rider 17%, xe máy 12%, xe đạp 21% | Vòng lặp phải tìm thêm ảnh có lớp yếu |
| Đêm, thời tiết không khó hơn | Hệ số đêm 1,00, mưa 1,03 | Không ưu tiên, nhưng vẫn theo dõi |
| Điểm khó gần như chỉ đo độ đông | Tương quan 0,90 với số vật | Cách chọn ảnh mới không cộng dồn theo số vật |
| Fine-tune bị quên ngay epoch 1 | lr nhảy khoảng 25 lần, đổi optimizer | Train tiếp trên toàn bộ dữ liệu đã có, cùng optimizer, có warmup |
| Hard subset chọn bằng lỗi M0 | — | Thay bằng test theo lát cắt, định nghĩa bằng nhãn thật |

### 1.2 Active learning là gì

Active learning là train theo vòng. Ở mỗi vòng, model hiện tại chỉ ra những ảnh **chưa có nhãn** đáng gán nhãn nhất, ta gán nhãn đúng các ảnh đó, train lại, rồi lặp.

Có một điểm khác quan trọng so với đợt trước. Đợt trước chọn ảnh bằng điểm khó FN + 0,5 × FP, mà điểm này cần **nhãn thật** của ảnh. Nói cách khác, đợt trước đã "nhìn đáp án" trước khi chọn. Ở bản này, nhánh chính chỉ được dùng dự đoán của model và thẻ ảnh. Nhãn của ảnh chỉ được "mở" sau khi ảnh đã được chọn, coi như vừa thuê người gán nhãn.

### 1.3 Ý tưởng: vòng lặp "tìm điểm yếu → train điểm yếu"

Sau mỗi vòng, model được phân tích lỗi theo nhóm trên tập dev (cùng ý tưởng với công cụ phân tích ca khó của đợt trước, cách tính ở mục 8.3) để chỉ ra model yếu nhất ở đâu. Vòng sau chọn ảnh nhắm đúng điểm yếu đó.

![Vòng lặp active learning](img/so_do_vong_lap.png)
*Một vòng gồm 5 việc. Ba nhánh chỉ khác nhau ở việc ② (cách chọn ảnh). Chi tiết ở mục 9.*

Ba nhánh được so sánh. Cả ba dùng cùng số ảnh và cùng cách train, chỉ khác cách chọn ảnh:

| Nhánh | Chọn 500 ảnh mỗi vòng | Vai trò |
|---|---|---|
| Random | Ngẫu nhiên | Đối chứng |
| **Targeted** | 300 ảnh nhắm điểm yếu + 150 ảnh model không chắc chắn + 50 ảnh ngẫu nhiên; **không dùng nhãn** | Phương pháp chính |
| Oracle | Như Targeted nhưng **được nhìn nhãn thật** | Mức trần |

Kế hoạch chi tiết nằm trong [`docs/KE_HOACH.md`](KE_HOACH.md).

---

## 2. Pipeline 10 bước

| Bước | Nội dung | Trạng thái |
|---|---|---|
| 0 | Chốt cấu hình và ngưỡng thành công | **Xong** |
| 1 | Khảo sát 80.000 ảnh: kho có những loại ảnh nào | **Xong** |
| 2 | Chia 5 tập theo tầng: base, dev, pool, test, holdout | **Xong** |
| 3 | Chốt bộ lát cắt test | **Xong** |
| 4 | Chuyển nhãn sang YOLO, lập danh sách ảnh từng tập, giấu nhãn pool | **Xong** |
| 5 | Train M0 ở 960 px tới khi hội tụ | **Xong** |
| 6 | Đánh giá M0, tìm điểm yếu đầu tiên | **Xong** |
| 7 | Vòng lặp active learning: 3 vòng × 500 ảnh × 3 nhánh | **Xong** |
| 8 | Đánh giá cuối, khoảng tin cậy, holdout | **Xong** |
| 9 | (Tùy chọn) Giả lập đêm khi train, cắt ô khi dự đoán | **Xong** |
| 10 | Báo cáo | **Bản đầy đủ** |

![Pipeline tổng thể](img/so_do_pipeline.png)
*Mười bước chia thành 4 giai đoạn. Holdout chỉ được dùng ở Bước 8. Bước 9 là thí nghiệm thêm, xuất phát từ model Targeted cuối.*

**Máy chạy:** PC của nhóm có GPU RTX 5050 8 GB (PyTorch 2.11 bản CUDA 12.8, Ultralytics 8.4, RAM 15,6 GB). Google Colab dùng làm dự phòng.

---

## 3. Bước 0 · Cấu hình

Mọi lựa chọn được ghi vào [`configs/config.yaml`](../configs/config.yaml) **trước khi train**, để không "đặt luật sau khi xem kết quả".

| Tham số | Giá trị | Lý do |
|---|---|---|
| Model | YOLO11n pretrained COCO | Giống đợt trước |
| Độ phân giải | 960 px | Vật nhỏ là nút thắt số 1 |
| Optimizer | AdamW cho M0 và mọi vòng | Tránh lỗi đổi optimizer của đợt trước |
| M0 | 60 epoch, chọn checkpoint tốt nhất trên dev (ban đầu dừng sớm sau 10 epoch, đã đổi ở Bước 5) | Đảm bảo hội tụ |
| Mỗi vòng | 12 epoch, lr0 0,0003, warmup 1 epoch, train trên toàn bộ ảnh đã có nhãn | Không quên |
| Ngân sách | 3 vòng × 500 ảnh | |
| Seed | 42 | Dự kiến chạy thêm nhánh Random seed 43; nhóm đã quyết định bỏ (mục 12.4) |

**Ngưỡng thành công (chốt trước):**
1. Sau vòng 3, recall của Targeted trên lát cắt "có lớp yếu" cao hơn Random **≥ 3 điểm**, và khoảng tin cậy 95% không chứa 0.
2. mAP50 tổng thể của Targeted không thấp hơn Random quá 0,5 điểm; không lát cắt nào tụt quá 1 điểm so với Random.
3. Model cuối của Targeted có mAP50 tổng thể cao hơn M0. Đợt trước chưa làm được điều này.

Ngưỡng 2 gồm hai điều kiện, nên các bảng sau tách thành 2a và 2b, tổng cộng **4 ngưỡng**.

---

## 4. Bước 1 · Khảo sát dữ liệu

### 4.1 Cách làm

Đây là góp ý số 1 của nhóm: phải biết kho có gì trước khi chia. Script [`scripts/step1_profile.py`](../scripts/step1_profile.py) đọc hai file nhãn gốc của BDD100K (`bdd100k_labels_images_train.json` 1,45 GB và `..._val.json` 208 MB). Script đọc từng phần, không nạp cả file vào RAM, và chạy xong trong khoảng 3 phút. Với mỗi ảnh, script ghi lại thời tiết, thời điểm, cảnh, số vật, số vật nhỏ, số vật bị che, và số vật của từng lớp.

Nhãn và ảnh khớp nhau: val có 10.000/10.000 ảnh có nhãn; train có 69.863 ảnh có nhãn. 137 ảnh train không có nhãn nên bị bỏ qua.

### 4.2 Kho có những loại ảnh nào

| Chỉ số | Giá trị |
|---|---|
| Ảnh có nhãn | 79.863 (train 69.863 + val 10.000) |
| Số vật (10 lớp) | 1.472.300, trung bình 18,4 vật/ảnh (ít nhất 3, nhiều nhất 91) |
| Thời điểm | Ngày 52,6% · Đêm 39,9% · Bình minh/hoàng hôn 7,3% · Không rõ 0,2% |
| Thời tiết | Quang 53,5% · U ám 12,5% · **Không rõ 11,6%** · Tuyết 7,9% · Mưa 7,3% · Ít mây 7,0% · Sương mù 0,2% |
| Cảnh | Phố 62,1% · Cao tốc 24,9% · Dân cư 11,7% · Khác 1,3% |
| Mật độ | Thưa (≤ 10 vật) 22,6% · Vừa (11–25) 56,5% · Đông (> 25) 20,9% |
| Vật nhỏ < 32 px | 55,2% số vật (riêng < 16 px: 20,6%) |
| Vật bị che | 47,3% |

Phân bố theo lớp (số vật):

| Lớp | Số vật | Tỉ lệ |
|---|---:|---:|
| car | 815.670 | 55,4% |
| traffic sign | 274.579 | 18,7% |
| traffic light | 212.981 | 14,5% |
| pedestrian | 104.602 | 7,1% |
| truck | 34.213 | 2,3% |
| bus | 13.269 | 0,9% |
| bicycle | 8.216 | 0,56% |
| rider | 5.165 | 0,35% |
| **motorcycle** | **3.454** | **0,23%** |
| train | 151 | 0,01% |

Các con số khớp với bài báo BDD100K (Yu et al., CVPR 2020). Số liệu tính từ `results/profile.csv` (mỗi ảnh một dòng: thời tiết, thời điểm, cảnh, số vật từng lớp).

### 4.3 Nhận xét

- **Lớp yếu rất hiếm.** Cứ khoảng 430 vật mới có 1 xe máy. Nếu chia ngẫu nhiên 3.000 ảnh như đợt trước thì chỉ được khoảng 130 xe máy, giải thích vì sao recall xe máy của M0 đợt trước chỉ 12%.
- **Hơn một nửa số vật nhỏ hơn 32 px.** Điều này khớp với phát hiện "vật nhỏ là nút thắt" của đợt trước.
- **11,6% ảnh không có thẻ thời tiết.** Phát hiện này làm thay đổi cách chia tầng (mục 5).
- **Ảnh ngày và đêm gần cân bằng** (53% và 40%), nên không cần chia lại theo thời điểm.

### 4.4 Ảnh mẫu

Script ghép 8 ảnh ngẫu nhiên của mỗi tầng thành một lưới (27 file trong [`results/samples/`](../results/samples/)). Góc trên trái mỗi ảnh ghi số vật.

![Ngày · trời tốt · thưa](img/ngay_tot_thua.jpg)
*Ngày, trời tốt, ảnh thưa (≤ 10 vật): chủ yếu cao tốc và đường vắng.*

![Ngày · trời tốt · đông](img/ngay_tot_dong.jpg)
*Ngày, trời tốt, ảnh đông (> 25 vật): phố đô thị, nhiều xe đỗ và biển báo.*

![Đêm · trời tốt · đông](img/dem_tot_dong.jpg)
*Đêm, trời tốt, ảnh đông: phố đêm, nhiều đèn giao thông và xe phía xa.*

![Ngày · trời xấu · vừa](img/ngay_xau_vua.jpg)
*Ngày, trời xấu (mưa/tuyết/sương), mật độ vừa.*

---

## 5. Bước 2 · Chia tập theo tầng

### 5.1 Vì sao chia theo tầng

Đợt trước chia ngẫu nhiên. Với tập lớn thì tỉ lệ các nhóm vẫn gần đúng, nhưng với tập nhỏ và nhóm hiếm thì có thể lệch. Ví dụ, nếu bốc ngẫu nhiên 1.000 ảnh dev, nhóm bình minh (7,3%) có thể ra từ khoảng 57 đến 89 ảnh tùy lần bốc. Ngoài ra, mật độ ảnh ảnh hưởng mạnh tới kết quả: ở đợt trước, ảnh thưa bị sót 42% còn ảnh đông bị sót 59%. Nếu tập test lỡ có nhiều ảnh đông hơn kho, điểm sẽ thấp đi mà không phải do model kém.

Chia theo tầng là **khóa tỉ lệ** của các nhóm quan trọng, để mỗi tập là một **bản thu nhỏ của kho**.

### 5.2 Cách chia

**Tầng** = thời điểm × thời tiết × mật độ:

| Yếu tố | Nhóm |
|---|---|
| Thời điểm | Ngày (gồm 0,2% "không rõ") · Đêm · Bình minh/hoàng hôn |
| Thời tiết | Tốt (quang, ít mây, u ám) · Xấu (mưa, tuyết, sương mù) · Không rõ |
| Mật độ | Thưa (≤ 10 vật) · Vừa (11–25) · Đông (> 25) |

Tổng cộng 3 × 3 × 3 = **27 tầng**. Plan ban đầu dự kiến 18 tầng (thời tiết chỉ có tốt/xấu). Khảo sát cho thấy 11,6% ảnh không có thẻ thời tiết, không xếp được vào tốt hay xấu, nên nhóm thêm nhóm "không rõ".

**Công thức:** với mỗi tầng, số ảnh lấy = (tỉ lệ của tầng đó trong kho nguồn) × cỡ tập, rồi chọn ngẫu nhiên đúng số đó (seed 42). Phần làm tròn dồn cho các tầng có phần lẻ lớn nhất để tổng luôn đúng.

Ví dụ: tầng "đêm · trời tốt · đông" có 3.265 ảnh, chiếm 4,67% kho train. Vì vậy base lấy 4,67% × 3.000 = **140** ảnh, dev **47**, pool **935**. Bên kho val, tầng này chiếm 4,86%, nên test lấy **243** ảnh.

**Vì sao không thêm yếu tố khác (lớp vật, loại cảnh)?** Mỗi yếu tố thêm vào sẽ nhân số tầng lên. Ngay với 27 tầng đã có tầng chỉ 31 ảnh ("đêm · không rõ · đông"). Tầng quá nhỏ thì chia tỉ lệ không còn ý nghĩa.

### 5.3 Năm tập dữ liệu

| Tập | Lấy từ | Số ảnh | Dùng để |
|---|---|---:|---|
| **base** | train | 3.000 | Train M0 |
| **dev** | train | 1.000 | Chọn checkpoint; tìm điểm yếu sau mỗi vòng |
| **pool** | train | 20.000 | Kho chọn ảnh mỗi vòng; nhãn bị "giấu" |
| **test** | val | 5.000 | Báo cáo kết quả mỗi vòng |
| **holdout** | val | 5.000 | Chỉ chạy **một lần** với model cuối |

So với đợt trước: pool tăng từ 7.000 lên 20.000; tập đánh giá tăng từ 2.000 lên 5.000; thêm holdout; m0val 500 ảnh được thay bằng dev 1.000 ảnh. 45.863 ảnh train còn lại chưa dùng, để dự trữ.

![Sơ đồ chia tập](img/so_do_chia_tap.png)
*Ba tập lấy từ kho train, hai tập lấy từ kho val. 45.863 ảnh train còn lại để dự trữ.*

**Vai trò của dev:** dev giống "bài kiểm tra thử", test là "đề thi thật", còn holdout là "đề dự phòng niêm phong". Mọi quyết định (chọn checkpoint, chọn điểm yếu, điều chỉnh lr) đều dựa trên dev, không dựa trên test. Nếu nhìn test để quyết định thì coi như "ôn đúng đề thi", và điểm test sẽ đẹp hơn thực tế.

### 5.4 Kết quả chia

| Tập | Số ảnh | Số vật | Vật/ảnh | Đêm | Thời tiết xấu | Ảnh đông | Ảnh thưa | Có lớp yếu | Xe máy | Rider | Xe đạp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kho train | 69.863 | 1.286.783 | 18,4 | 40,0% | 15,4% | 20,8% | 22,6% | 9,1% | 3.002 | 4.516 | 7.209 |
| **base** | 3.000 | 55.017 | 18,3 | 40,0% | 15,4% | 20,8% | 22,6% | 9,5% | 132 | 209 | 321 |
| **dev** | 1.000 | 18.309 | 18,3 | 40,0% | 15,3% | 20,8% | 22,6% | 9,8% | 50 | 60 | 76 |
| **pool** | 20.000 | 368.259 | 18,4 | 40,0% | 15,4% | 20,8% | 22,6% | 9,1% | 918 | 1.277 | 2.065 |
| Kho val | 10.000 | 185.517 | 18,6 | 39,3% | 15,2% | 21,3% | 22,4% | 8,8% | 452 | 649 | 1.007 |
| **test** | 5.000 | 92.901 | 18,6 | 39,3% | 15,2% | 21,3% | 22,4% | 8,8% | 228 | 320 | 520 |
| **holdout** | 5.000 | 92.616 | 18,5 | 39,2% | 15,2% | 21,3% | 22,4% | 8,8% | 224 | 329 | 487 |

*Nguồn: [results/SPLIT.md](../results/SPLIT.md). Danh sách ảnh từng tập: `results/splits/`.*

- Tỉ lệ đêm, thời tiết xấu, ảnh đông, ảnh thưa của mỗi tập **khớp kho tới khoảng 0,1 điểm %**.
- Tỉ lệ ảnh có lớp yếu không nằm trong tiêu chí chia nên lệch nhẹ (base 9,5%, dev 9,8% so với 9,1% của kho). Mức lệch này chấp nhận được.
- **Pool có 918 xe máy, gấp khoảng 7 lần base.** Đây là nguồn để vòng lặp bù lớp yếu.
- Không có ảnh trùng giữa các tập (script tự kiểm tra).

### 5.5 Base 3.000 ảnh gồm những ảnh gì

| Thời điểm · thời tiết | Thưa (≤ 10) | Vừa (11–25) | Đông (> 25) | Cộng |
|---|---:|---:|---:|---:|
| Ngày · tốt | 191 | 582 | 269 | 1.042 |
| Ngày · xấu | 51 | 129 | 53 | 233 |
| Ngày · không rõ | 64 | 157 | 86 | 307 |
| Đêm · tốt | 272 | 576 | 140 | 988 |
| Đêm · xấu | 49 | 123 | 22 | 194 |
| Đêm · không rõ | 10 | 8 | 1 | 19 |
| Bình minh/hoàng hôn · tốt | 31 | 92 | 37 | 160 |
| Bình minh/hoàng hôn · xấu | 6 | 20 | 8 | 34 |
| Bình minh/hoàng hôn · không rõ | 4 | 12 | 7 | 23 |
| **Cộng** | **678** | **1.699** | **623** | **3.000** |

Bảng đầy đủ 27 tầng cho cả 5 tập nằm ở Phụ lục A và trong [results/SPLIT.md](../results/SPLIT.md).

---

## 6. Bước 3 · Bộ lát cắt test

### 6.1 Vì sao không dùng lại Hard subset của đợt trước

Hard subset đợt trước là 30% ảnh eval mà **M0 làm sai nhiều nhất**. Cách chọn này có hai thiên lệch:
- **Hồi quy về trung bình:** một phần lỗi của M0 trên các ảnh đó là do ngẫu nhiên. Model khác chạy lại thì tự nhiên khá hơn trên chính các ảnh đó, kể cả khi không thật sự giỏi hơn.
- **Vòng tròn:** tập HARD và Hard subset dùng cùng một công thức điểm khó.

Hard subset vẫn được chạy lại để so với đợt trước, nhưng không còn là bằng chứng chính.

### 6.2 Lát cắt là gì

Lát cắt là một "góc nhìn" lọc ra từ **cùng** 5.000 ảnh test, không phải một tập ảnh riêng. Một ảnh có thể thuộc nhiều lát cắt. Ví dụ ảnh đêm có xe máy và 30 vật thuộc cùng lúc "đêm", "có lớp yếu" và "ảnh đông". Model chạy một lần trên 5.000 ảnh, sau đó ta tính điểm riêng cho từng lát cắt.

Nguyên tắc:
1. Lát cắt định nghĩa **chỉ bằng nhãn thật và thẻ ảnh**, không dựa vào lỗi của model nào, nên mọi model được chấm trên cùng một đề.
2. Chốt **trước khi train**.
3. Mỗi lát cắt cần khoảng 300 ảnh hoặc 500 vật trở lên; ít hơn thì chỉ để tham khảo.

Cách làm này giống cách ngành ADAS kiểm thử theo **kịch bản**: chấm từng tình huống xe sẽ gặp, không chỉ một con số chung.

### 6.3 Số liệu từng lát cắt

| Lát cắt | Cấp | test | holdout | dev |
|---|---|---:|---:|---:|
| Tổng thể | ảnh | 5.000 ảnh (92.901 vật) | 5.000 ảnh (92.616 vật) | 1.000 ảnh (18.309 vật) |
| Vật nhỏ (< 32 px) | vật | 51.510 vật | 51.210 vật | 10.175 vật |
| Vật rất nhỏ (< 16 px) | vật | 19.077 vật | 19.035 vật | 3.849 vật |
| Vật bị che | vật | 43.758 vật | 43.898 vật | 8.863 vật |
| Ảnh nhiều vật nhỏ (≥ 60% vật < 32 px) | ảnh | 1.933 ảnh | 1.950 ảnh | 406 ảnh |
| Ảnh đông (> 25 vật) | ảnh | 1.063 ảnh | 1.065 ảnh | 208 ảnh |
| Ảnh thưa (≤ 10 vật) | ảnh | 1.121 ảnh | 1.121 ảnh | 226 ảnh |
| **Có lớp yếu** (rider / xe máy / xe đạp) | ảnh | **441 ảnh** | 442 ảnh | 98 ảnh |
| Có rider | ảnh | 261 ảnh | 254 ảnh | 52 ảnh |
| Có xe máy | ảnh | 171 ảnh | 163 ảnh | 40 ảnh |
| Có xe đạp | ảnh | 289 ảnh | 289 ảnh | 57 ảnh |
| Có bus | ảnh | 614 ảnh | 628 ảnh | 138 ảnh |
| Đêm | ảnh | 1.967 ảnh | 1.962 ảnh | 400 ảnh |
| Bình minh/hoàng hôn | ảnh | 387 ảnh | 391 ảnh | 71 ảnh |
| Thời tiết xấu | ảnh | 762 ảnh | 758 ảnh | 153 ảnh |
| Cao tốc | ảnh | 1.234 ảnh | 1.265 ảnh | 244 ảnh |

*Nguồn: [results/slices.csv](../results/slices.csv). Danh sách ảnh từng lát cắt: `results/slices_test/`.*

**Nhận xét:**
- Phần lớn lát cắt đủ mẫu.
- **Từng lớp yếu riêng lẻ chưa đủ 300 ảnh trên test** (xe máy 171, rider 261, xe đạp 289). Vì vậy **lát cắt chính cho lớp yếu là "Có lớp yếu" gộp**: 441 ảnh, 1.068 vật lớp yếu. Từng lớp riêng chỉ để tham khảo, kèm khoảng tin cậy.
- **Dev chỉ có 50 xe máy, 60 rider, 76 xe đạp.** Khi tìm điểm yếu trên dev, lớp yếu sẽ được xét theo nhóm gộp (186 vật).

### 6.4 Cách đọc kết quả sau này

Mỗi chênh lệch giữa hai model sẽ kèm **khoảng tin cậy 95%**, tính bằng cách lấy mẫu lại ảnh test (bootstrap): 1.000 lần khi báo cáo một model (Bước 6), và 300 lần khi so từng cặp model (Bước 7–9) để mỗi lần so chỉ mất khoảng 1 phút. Ví dụ với số giả định: trên lát cắt "Có lớp yếu", Targeted hơn Random 8 điểm recall, khoảng tin cậy [+4; +12]. Khoảng này không chứa 0, nên kết luận được là "nhắm điểm yếu giúp thật".

---

## 7. Bước 4 · Chuẩn bị dữ liệu cho train

### 7.1 Việc cần làm

YOLO cần mỗi ảnh có một file nhãn `.txt`. Mỗi dòng của file là một vật: `lớp  tâm_x  tâm_y  rộng  cao`, toạ độ chia theo kích thước ảnh (0–1). Script [`scripts/step4_yolo.py`](../scripts/step4_yolo.py) đọc file nhãn gốc của BDD100K và ghi file `.txt` cho 34.000 ảnh đã chia ở Bước 2 (base, dev, pool, test, holdout). Script giữ 10 lớp detection và bỏ vạch kẻ đường, vùng lái được.

### 7.2 Hai điểm khác plan

1. **Không chép ảnh.** Plan dự kiến chép ảnh vào từng thư mục tập (khoảng 3,5 GB). Ultralytics nhận được **file danh sách ảnh**, nên mỗi tập chỉ cần một file `lists/<tập>.txt` liệt kê đường dẫn ảnh gốc. Cách này không tốn thêm ổ cứng. Thêm ảnh vào một vòng cũng chỉ là thêm dòng vào danh sách.
2. **Script chạy tiếp được nếu bị ngắt.** File nhãn train nặng 1,45 GB và máy ảo chỉ cho mỗi lệnh chạy khoảng 3 phút. Vì vậy script ghi lại vị trí đang đọc và chạy tiếp ở lần sau. Lần này cần 3 lần chạy, tổng khoảng 6 phút.

### 7.3 Giấu nhãn pool

Đây là điều kiện để active learning **công bằng**: lúc chọn ảnh, nhánh Targeted không được biết ảnh pool có gì.

| Nhãn của | Nằm ở | Ai thấy |
|---|---|---|
| base, dev, test, holdout | `images_hf/labels/100k/...`, cạnh thư mục ảnh | Ultralytics tự tìm khi train và đánh giá |
| pool (20.000 ảnh) | `data/prepared/pool_labels_hidden/` | **Không ai**, cho tới khi ảnh được chọn |

Khi một vòng chọn xong 500 ảnh, hàm `reveal_labels()` chép nhãn của **đúng 500 ảnh đó** từ thư mục ẩn sang thư mục nhãn, coi như vừa thuê người gán nhãn. Script chọn ảnh chỉ đọc ảnh và dự đoán của model, không đọc thư mục ẩn. Riêng nhánh Oracle được phép đọc thư mục ẩn, vì đó là mức trần.

### 7.4 Kiểm tra

| Kiểm tra | Kết quả |
|---|---|
| Số file nhãn | 14.000 file nhãn hiện (3.000 + 1.000 + 5.000 + 5.000) và 20.000 file nhãn pool trong thư mục ẩn |
| Nhãn pool có bị lộ ra thư mục nhãn hiện không | 0 file |
| Số vật từng tập so với Bước 2 | Khớp hoàn toàn (base 55.017, dev 18.309, pool 368.259, test 92.901, holdout 92.616) |
| Kích thước ảnh | 200/200 ảnh lấy ngẫu nhiên đều 1280 × 720, đúng giả định khi chia toạ độ |
| Vẽ thử khung từ file YOLO | Khung khớp vật (hình dưới) |

Số vật từng lớp sau khi chuyển: (nguồn: `data/prepared/STEP4.md`)

| Tập | Ảnh | Vật | pedestrian | rider | car | truck | bus | train | motorcycle | bicycle | traffic light | traffic sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 3.000 | 55.017 | 3.886 | 209 | 29.952 | 1.310 | 457 | 7 | 132 | 321 | 8.272 | 10.471 |
| dev | 1.000 | 18.309 | 1.208 | 60 | 10.393 | 417 | 194 | 0 | 50 | 76 | 2.514 | 3.397 |
| pool (ẩn) | 20.000 | 368.259 | 25.857 | 1.277 | 204.593 | 8.532 | 3.295 | 29 | 918 | 2.065 | 53.056 | 68.637 |
| test | 5.000 | 92.901 | 6.526 | 320 | 51.123 | 2.142 | 791 | 12 | 228 | 520 | 13.587 | 17.652 |
| holdout | 5.000 | 92.616 | 6.735 | 329 | 51.381 | 2.102 | 806 | 3 | 224 | 487 | 13.296 | 17.253 |

**Lớp train gần như không có mẫu** (base 7, dev 0). Kết quả của lớp này sẽ không được dùng để kết luận, giống đợt trước.

![Kiểm tra nhãn YOLO](img/step4_nhan_yolo.jpg)
*Bốn ảnh base có lớp yếu, vẽ lại từ file nhãn YOLO. Khung dày là rider, xe máy, xe đạp.*

### 7.5 Đầu ra

| File | Nội dung |
|---|---|
| `data/prepared/lists/{base,dev,pool,test,holdout}.txt` | Danh sách đường dẫn ảnh từng tập |
| `data/prepared/data_m0.yaml` | Train trên base, chọn checkpoint trên dev (dùng ở Bước 5) |
| `data/prepared/data_eval_test.yaml`, `data_eval_holdout.yaml` | Đánh giá trên test và holdout |
| `data/prepared/pool_labels_hidden/` | Nhãn pool, bị giấu |
| `data/prepared/STEP4.md` | Bảng thống kê ở trên |

## 8. Bước 5–6 · M0 và điểm yếu đầu tiên

### 8.1 Bước 5 · Train M0

**Cách chạy:** script [`scripts/step5_train_m0.py`](../scripts/step5_train_m0.py). Script đọc tham số từ [`configs/config.yaml`](../configs/config.yaml), train trên base 3.000 ảnh, và sau mỗi epoch chấm trên dev 1.000 ảnh. Sau mỗi epoch, script ghi file `TIEN_DO.md` gồm epoch, tốc độ, thời gian còn lại và mAP trên dev, để theo dõi trong lúc train.

**Sự cố và cách xử lý:**

| Sự cố | Nguyên nhân | Cách xử lý |
|---|---|---|
| Lần chạy đầu báo hết bộ nhớ, sau đó báo `paging file is too small` | Trên Windows, mỗi tiến trình đọc ảnh nạp lại cả PyTorch và CUDA. Với 8 tiến trình, Windows hết bộ nhớ ảo. Lỗi **không phải do GPU**. | Giảm xuống 4 tiến trình. Batch 16 ở 960 px chỉ dùng 5,7/8 GB VRAM. |
| Lần train đầu tự dừng ở epoch 41 | Dừng sớm theo mAP50-95 trên dev với patience 10. Chỉ số này dao động mạnh trên 1.000 ảnh, nên train bị dừng **trước** 10 epoch cuối, là giai đoạn tắt mosaic và hạ lr. Khi dừng, mAP50 vẫn đang tăng. | Train lại đủ 60 epoch (patience 60). Checkpoint tốt nhất vẫn chọn theo dev. Quyết định này đã ghi vào cấu hình. |

**Kết quả:**

| | Lần 1 (dừng sớm) | **M0 chính thức (đủ 60 epoch)** |
|---|---:|---:|
| Số epoch | 41 | 60 |
| Epoch tốt nhất | 31 | **46** |
| Dev mAP50 | 44,7% | **47,3%** |
| Dev mAP50-95 | 24,4% | **25,0%** |
| Thời gian | 33 phút | 47 phút (45 giây/epoch, khoảng 66 ảnh/giây) |

![Đường học của M0 trên dev](img/step5_m0_dev.png)
*Hai lần train cho kết quả trùng khớp tới epoch 41, nhờ seed cố định và chế độ deterministic, nên kết quả tái lập được. Sau epoch 41, M0 còn tăng thêm khoảng 1,5 điểm mAP50 và đạt đỉnh ở epoch 46. Giai đoạn tắt mosaic (epoch 51–60) không tăng thêm, nên M0 đã thật sự hội tụ.*

**Nhận xét:**
- **M0 đã hội tụ:** mAP50 trên dev đi ngang quanh 46–47% trong 15 epoch cuối, trong khi lr đã giảm gần về 0.
- **Chưa so trực tiếp được với đợt trước.** M0 đợt trước đạt 32,6% mAP50 trên eval 2.000 ảnh ở 640 px. Hai con số đo trên hai tập khác nhau, nên phép so công bằng hơn làm ở Bước 6 (mục 8.2).
- **Thời gian thực ngắn hơn ước tính:** 45 giây/epoch so với dự kiến khoảng 1 phút.

### 8.2 Bước 6 · Đánh giá M0 trên test

**Cách chấm:** script [`scripts/eval_slices.py`](../scripts/eval_slices.py) chạy M0 trên 5.000 ảnh test (960 px, conf ≥ 0,001), rồi ghép dự đoán với nhãn (cùng lớp, IoU ≥ 0,5). Từ đó tính mAP50, recall và precision ở ngưỡng 0,25 cho từng lát cắt và từng lớp, kèm khoảng tin cậy 95% (bootstrap 1.000 lần trên ảnh). mAP tính trung bình trên 9 lớp. Lớp *train* bị bỏ ra vì test chỉ có 12 vật và base chỉ có 7, không đủ để học hay đo.

**Tổng thể:** mAP50 **44,3%** [43,2–45,9] · recall 61,9% · precision 66,2%.

So với đợt trước (M0 đợt trước ở 640 px: mAP50 32,6% trên 2.000 ảnh val, tính cả lớp train), nếu tính cả lớp train như đợt trước thì M0 bản này đạt 39,9%, **cao hơn khoảng 7 điểm**. Hai tập chấm khác nhau nên con số này chỉ để tham khảo. Recall lớp yếu cải thiện rõ: rider 17% → 30%, xe máy 12% → 26%, xe đạp 21% → 31%.

#### Theo lớp

| Lớp | Vật trên test | AP50 | Recall@0,25 | Precision@0,25 |
|---|---:|---:|---:|---:|
| car | 51.123 | 74,2 | 68,8 | 71,4 |
| traffic sign | 17.652 | 57,9 | 56,4 | 61,6 |
| traffic light | 13.587 | 54,9 | 55,8 | 57,6 |
| pedestrian | 6.526 | 54,4 | 50,2 | 61,8 |
| truck | 2.142 | 42,8 | 44,2 | 55,7 |
| bus | 791 | 34,9 | 38,4 | 52,3 |
| bicycle | 520 | **29,5** | **31,0** | 40,1 |
| rider | 320 | **27,4** | **30,3** | 38,6 |
| motorcycle | 228 | **23,2** | **26,3** | 32,3 |
| train | 12 | – | 0 | – |

Quy luật rất rõ: **lớp càng ít mẫu trong base thì càng kém.** Ba lớp yếu đứng cuối, xếp ngay sau là bus và truck.

#### Theo kích thước vật

| Kích thước (px) | Tỉ lệ vật | Recall@0,25 |
|---|---:|---:|
| < 8 | 0,8% | 3,4% |
| 8–16 | 19,8% | 31,2% |
| 16–32 | 34,9% | 57,3% |
| 32–64 | 24,0% | 74,4% |
| 64–128 | 12,3% | 83,7% |
| ≥ 128 | 8,3% | 91,8% |

Vật nhỏ vẫn là nút thắt. Tuy vậy, vật 16–32 px đã được tìm thấy 57%, khá hơn hẳn mức của đợt trước.

#### Theo lát cắt (mAP50)

| Lát cắt | Ảnh | mAP50 [KTC 95%] |
|---|---:|---:|
| Bình minh/hoàng hôn | 387 | 50,3 [46,5–54,6] |
| Có lớp yếu | 441 | 47,0 [45,0–49,2] |
| Ảnh đông | 1.063 | 44,2 [42,4–46,6] |
| Ảnh thưa | 1.121 | 41,9 [38,3–47,2] |
| Thời tiết xấu | 762 | 41,7 [38,5–46,0] |
| Ảnh nhiều vật nhỏ | 1.933 | 40,6 [38,7–43,1] |
| Đêm | 1.967 | 38,4 [36,5–41,2] |
| Cao tốc | 1.234 | 37,8 [34,6–42,3] |

Recall của **vật lớp yếu** là **29,8%** [26,3–33,3]. Con số này tụt mạnh ở ban đêm (20%), khi trời xấu (18%) và trên cao tốc (16%). Đây là **mốc xuất phát** cho ngưỡng thành công số 1: nhánh Targeted phải hơn Random ít nhất 3 điểm.

Bảng đầy đủ, kèm khoảng tin cậy của từng chỉ số, nằm ở [`results/eval/report_test_m0.md`](../results/eval/report_test_m0.md).

### 8.3 Bước 6 · Tìm điểm yếu trên dev

Theo plan, điểm yếu được tìm trên **dev**, không phải test, để không "ôn đúng đề thi".

**Lỗi vượt** của một nhóm là số vật bị sót **nhiều hơn mức bình thường**:

> lỗi vượt = (số vật bị sót trong nhóm) − (số vật của nhóm × tỉ lệ sót chung)

Nhóm có lỗi vượt lớn là nhóm mà nếu sửa được thì số vật bị sót giảm nhiều nhất. Trên dev, M0 sót 38,9% số vật (18.309 vật).

| Nhóm | Số vật | Tỉ lệ sót | Hệ số so với chung | Lỗi vượt |
|---|---:|---:|---:|---:|
| Vật rất nhỏ < 16 px | 3.849 | 70,7% | 1,82 | 1.222 |
| Vật bị che | 8.863 | 46,3% | 1,19 | 651 |
| Vật nhỏ 16–32 px | 6.326 | 43,5% | 1,12 | 289 |
| Ảnh đông > 25 vật | 6.758 | 42,5% | 1,09 | 240 |
| traffic sign | 3.397 | 45,8% | 1,18 | 234 |
| pedestrian | 1.208 | 52,9% | 1,36 | 169 |
| traffic light | 2.514 | 45,5% | 1,17 | 166 |
| truck | 417 | 58,0% | 1,49 | 80 |
| Đêm | 6.497 | 40,1% | 1,03 | 75 |
| Cao tốc | 3.595 | 40,9% | 1,05 | 71 |
| bus | 194 | 61,3% | 1,58 | 44 |
| **Lớp yếu gộp** | 186 | 60,8% | **1,56** | 41 |
| Thời tiết xấu | 2.694 | 39,0% | 1,00 | 2 |
| car | 10.393 | 31,9% | 0,82 | −733 |

Thứ tự trên test (92.901 vật) gần như y hệt. Như vậy dev đủ tin cậy để chọn điểm yếu.

**Nhóm nào sửa được bằng cách thêm ảnh?** Lỗi vượt cao chưa có nghĩa là thêm ảnh sẽ sửa được. Để phân biệt, mình xem từng lớp bị sót **vì nhỏ** hay **vì thiếu mẫu**:

| Lớp (dev) | Trong số vật bị sót, phần < 16 px | Tỉ lệ sót khi vật ≥ 32 px |
|---|---:|---:|
| traffic light | 67% | 22% |
| traffic sign | 49% | 23% |
| pedestrian | 18% | 32% |
| truck | 5% | **51%** |
| bus | 2% | **55%** |
| lớp yếu gộp | 8% | **50%** (test: 61%) |

- **Đèn và biển báo** bị sót chủ yếu vì quá nhỏ. Khi đủ lớn, model tìm được gần 80%. Đây là giới hạn của độ phân giải, thêm ảnh khó giúp.
- **Vật rất nhỏ và vật bị che** cũng vậy: giới hạn nằm ở độ phân giải và ở chính nhãn, không phải ở dữ liệu.
- **"Ảnh đông"** gần như chỉ đo số vật. Chọn theo nhóm này sẽ lặp lại thiên lệch "chọn ảnh đông" của đợt trước.
- **Lớp yếu, truck, bus** bị sót khoảng một nửa **ngay cả khi vật to, rõ**. Đây là dấu hiệu của **thiếu mẫu**, đúng loại lỗi mà thêm ảnh sửa được. Pool có 918 xe máy, 1.277 rider, 2.065 xe đạp, 8.532 truck và 3.295 bus để chọn.
- Thêm một chi tiết: trong số rider bị sót, 46 vật bị nhận nhầm thành pedestrian. Đây cũng là dấu hiệu thiếu mẫu rider.

**Điểm yếu chốt cho vòng 1 (nhóm chọn 09/12):** (1) lớp yếu gộp (rider, xe máy, xe đạp), (2) xe lớn hiếm (truck, bus). Mỗi điểm yếu được 150 trong 300 ảnh "nhắm điểm yếu".

![Kích thước vật và lỗi vượt](img/step6_kich_thuoc_loi_vuot.png)
*Trái: recall của M0 tăng đều theo kích thước vật; vật < 16 px chỉ được tìm thấy khoảng 30%. Phải: các nhóm đứng đầu về lỗi vượt (xám) phần lớn bị sót vì độ phân giải. Nhóm được chọn (xanh) có lỗi vượt nhỏ hơn nhưng bị sót khoảng một nửa ngay cả khi vật to, tức là thiếu mẫu.*

Phương án bị loại: chọn đúng 2 nhóm đứng đầu theo lỗi vượt (ảnh đông, traffic sign). Cách này dễ lặp lại thiên lệch "chọn ảnh đông" của đợt trước, và lỗi của traffic sign phần lớn do vật quá nhỏ, không phải do thiếu mẫu.

## 9. Bước 7 · Vòng lặp active learning

**Cách chạy:** mỗi vòng dùng một lệnh [`scripts/al_round.py`](../scripts/al_round.py), chạy lần lượt 3 nhánh. Với mỗi nhánh, script chọn 500 ảnh từ pool, mở nhãn đúng 500 ảnh đó, rồi train tiếp từ model vòng trước trên **toàn bộ** ảnh đã có nhãn (12 epoch, AdamW, lr0 0,0003, warmup 1 epoch). Cuối cùng script chấm trên test và dev. Nhật ký chi tiết nằm ở [`results/NHAT_KY_VONG_LAP.md`](../results/NHAT_KY_VONG_LAP.md).

![Vòng lặp active learning](img/so_do_vong_lap.png)

![Cách Targeted chọn ảnh](img/so_do_chon_anh.png)
*Targeted chỉ dùng dự đoán của model, không đọc nhãn. Oracle đi theo đúng sơ đồ này nhưng thay điểm bằng số liệu từ nhãn thật: số vật thật thuộc lớp điểm yếu, và độ khó FN + 0,5 FP.*

**Vì sao Targeted chọn được đúng ảnh dù không nhìn nhãn.** Model hiện tại vẫn "thấy" được phần lớn xe máy, chỉ là độ tin cậy thấp. Targeted cộng độ tin cậy của mọi hộp dự đoán thuộc lớp điểm yếu, kể cả hộp yếu tới 0,05. Ảnh có tổng điểm cao là ảnh nhiều khả năng chứa lớp đó. Kết quả ở mục 9.1: không cần nhãn, Targeted vẫn gom được khoảng 5 lần số vật lớp yếu so với chọn ngẫu nhiên, đạt khoảng 77% mức của Oracle.

### 9.1 Vòng 1 · Điểm yếu: lớp yếu (rider, xe máy, xe đạp) và truck/bus

**500 ảnh mỗi nhánh chọn được có gì** (đếm sau khi đã mở nhãn): Nguồn: [results/NHAT_KY_VONG_LAP.md](../results/NHAT_KY_VONG_LAP.md). Danh sách ảnh từng nhánh, từng vòng: `data/prepared/al/`.

| Nhánh | Vật | Xe máy | Rider | Xe đạp | Truck | Bus | Ảnh đêm | Ảnh đông |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 9.229 | 18 | 34 | 60 | 222 | 68 | 200 | 110 |
| **Targeted** (không nhìn nhãn) | 11.221 | **98** | **165** | **277** | **585** | **260** | 90 | 178 |
| Oracle (nhìn nhãn) | 14.001 | 134 | 219 | 353 | 730 | 279 | 80 | 263 |

- **Không cần nhìn nhãn, Targeted vẫn gom được khoảng 5 lần số vật lớp yếu** so với Random (540 so với 112) và gấp khoảng 3 lần số truck/bus. Kết quả này đạt khoảng 77% mức của Oracle.
- **Mặt trái:** Targeted chọn ít ảnh đêm hơn hẳn (90 so với 200). Model chủ yếu "nhận ra" lớp yếu vào ban ngày, nên ảnh ban đêm, nơi lớp yếu bị sót nặng nhất, ít được chọn. Đây là thiên lệch cần theo dõi.
- Ảnh Oracle chọn đông hơn (263 ảnh đông), vì điểm FN + 0,5 FP vẫn ưu tiên ảnh nhiều vật, giống đợt trước.

**Thời gian:** Random 13 phút, Targeted khoảng 18 phút (6 phút chọn ảnh, 12 phút train), Oracle khoảng 13 phút.

**Kết quả trên test** (5.000 ảnh). Chênh lệch kèm khoảng tin cậy 95% (bootstrap ghép cặp 300 lần); dấu * nghĩa là khoảng tin cậy không chứa 0. Bảng đầy đủ: [results/so_sanh_vong1.md](../results/so_sanh_vong1.md).

| Chỉ số | M0 | Random | **Targeted** | Oracle | Targeted − Random | Oracle − Random | Targeted − M0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mAP50 tổng (9 lớp) | 44,3 | 44,7 | **45,9** | 45,4 | **+1,2** [+0,5; +1,8]* | +0,7 [0,0; +1,2]* | **+1,6** [+1,0; +2,2]* |
| mAP50 lớp yếu (rider, xe máy, xe đạp) | 26,7 | 27,0 | **28,7** | 28,5 | +1,7 [−0,1; +3,6] | +1,5 [−0,1; +3,1] | +2,0 [+0,2; +3,8]* |
| mAP50 truck + bus | 38,9 | 39,2 | **41,9** | 41,4 | **+2,7** [+1,4; +3,8]* | +2,2 [+1,0; +3,5]* | +3,0 [+2,0; +4,0]* |
| Recall@0,25 vật lớp yếu | 29,8 | 26,7 | 27,7 | 28,7 | +1,0 [−0,8; +2,9] | +2,0 [+0,1; +4,0]* | −2,1 [−3,9; −0,4]* |
| AP50 rider | 27,4 | 27,9 | 30,9 | 29,8 | +3,0 [−0,5; +5,9] | +2,0 | +3,5* |
| AP50 xe máy | 23,2 | 23,0 | 23,3 | 24,1 | +0,3 [−2,6; +4,2] | +1,1 | +0,1 |
| AP50 xe đạp | 29,5 | 30,2 | 32,0 | 31,7 | +1,8 [−0,8; +4,1] | +1,5 | +2,5* |
| AP50 truck | 42,8 | 43,4 | 44,2 | 44,3 | +0,9 [−0,2; +2,1] | +0,9 | +1,4* |
| AP50 bus | 34,9 | 35,0 | **39,5** | 38,6 | **+4,5** [+2,4; +6,5]* | +3,5* | +4,6* |

**Theo lát cắt (mAP50):** Targeted cao hơn hoặc bằng Random ở mọi lát cắt ảnh, trừ cao tốc (38,3 so với 39,4). Ví dụ: đêm 40,4 so với 39,3, ảnh đông 46,1 so với 44,7, có lớp yếu 48,2 so với 46,7.

**Đọc kết quả vòng 1:**
1. **Targeted tốt hơn Random và tốt hơn M0 một cách có ý nghĩa thống kê** về mAP50 tổng (+1,2 và +1,6 điểm). Đợt trước không đạt được điều này, khi fine-tune làm model **kém đi** so với M0.
2. **Hiệu quả rõ nhất ở bus (+4,5 AP)** và truck/bus nói chung (+2,7). Lớp yếu cũng tăng (+1,7 AP) nhưng chưa vượt ngưỡng thống kê sau 1 vòng, vì test chỉ có 1.068 vật lớp yếu. Riêng xe máy gần như không đổi.
3. **Targeted ngang hoặc hơn Oracle**, dù không nhìn nhãn. Oracle chọn ảnh đông nhiều vật hơn, nên tăng ít hơn ở mAP tổng.
4. **Recall@0,25 của lớp yếu GIẢM ở cả 3 nhánh** so với M0, trong khi AP của lớp yếu lại tăng. Nghĩa là sau khi train tiếp, model **tự tin thấp hơn** với lớp yếu: vẫn tìm đúng vật, nhưng điểm tin cậy thường dưới 0,25. Chỉ số chính đã chốt trước (recall ở ngưỡng 0,25) vì vậy bị ảnh hưởng bởi độ tin cậy, chứ không chỉ bởi việc model có tìm thấy vật hay không. Mục 9.2 đề xuất cách xử lý.
5. **Tác dụng phụ:** pedestrian của Targeted tụt nhẹ. Recall@0,25 trên test là 48,3 so với 50,4 của Random, nhưng AP gần như không đổi (54,4 so với 54,6).

### 9.2 Chuẩn bị vòng 2

**Điểm yếu trên dev của model Targeted vòng 1** (lỗi vượt, chỉ tính các nhóm thêm ảnh có thể sửa được):

| Nhóm | Tỉ lệ sót | Sót khi vật ≥ 32 px | Lỗi vượt | So với M0 |
|---|---:|---:|---:|---|
| pedestrian | 55,5% | 35,6% | 210 | Tăng (M0: 169) |
| truck + bus | 58,4% | 51,0% | 124 | Gần như không đổi |
| lớp yếu gộp | 66,1% | 56,8% | 52 | Tăng nhẹ (M0: 41) |
| lớp yếu ban đêm | 85,2% | 82,6% | 13 (chỉ 27 vật) | Nặng nhất |

Vật rất nhỏ, vật bị che, traffic sign và traffic light vẫn đứng đầu về lỗi vượt, nhưng như phân tích ở Bước 6, đó là giới hạn của độ phân giải chứ không phải do thiếu mẫu.

**Điểm yếu chốt cho vòng 2 (nhóm chọn 09/12):** (1) lớp yếu gộp, (2) pedestrian. Truck/bus đã tăng mạnh ở vòng 1 (bus +4,5 AP) nên được thay bằng pedestrian. Pedestrian là nhóm sửa được có lỗi vượt cao nhất, đang tụt nhẹ, và hay bị nhầm với rider.

### 9.3 Vòng 2 · Điểm yếu: lớp yếu và pedestrian

**500 ảnh mỗi nhánh chọn được:** Nguồn: [results/NHAT_KY_VONG_LAP.md](../results/NHAT_KY_VONG_LAP.md).

| Nhánh | Vật | Xe máy | Rider | Xe đạp | Truck | Bus | Ảnh đêm | Ảnh đông |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 9.341 | 24 | 38 | 36 | 247 | 75 | 189 | 114 |
| **Targeted** | 12.940 | **70** | **170** | **270** | 302 | 146 | 96 | 236 |
| Oracle | 14.877 | 121 | 215 | 295 | 314 | 154 | 107 | 316 |

Targeted lại gom được khoảng 5 lần số vật lớp yếu so với Random (510 so với 98). Ảnh đêm vẫn ít (96 so với 189).

**Kết quả trên test sau vòng 2** (4.000 ảnh có nhãn mỗi nhánh; bootstrap ghép cặp 300 lần): Bảng đầy đủ: [results/so_sanh_vong2.md](../results/so_sanh_vong2.md).

| Chỉ số | M0 | Random r2 | **Targeted r2** | Oracle r2 | Targeted − Random | Oracle − Random | Targeted − M0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mAP50 tổng (9 lớp) | 44,3 | 43,8 | **46,5** | 46,4 | **+2,7** [+2,0; +3,4]* | +2,6* | **+2,1** [+1,4; +2,7]* |
| mAP50 lớp yếu | 26,7 | 25,1 | **30,0** | 29,1 | **+4,8** [+2,7; +7,0]* | +3,9* | **+3,3** [+1,3; +5,2]* |
| mAP50 truck + bus | 38,9 | 38,1 | **42,8** | 42,1 | **+4,7** [+3,5; +6,1]* | +4,1* | +3,9* |
| **Recall@0,25 vật lớp yếu** (chỉ số chính) | 29,8 | 28,5 | **32,8** | 29,2 | **+4,3** [+2,6; +6,2]* | +0,7 | +3,0* |
| Recall@0,25 pedestrian | 50,2 | 53,8 | 50,3 | 49,9 | −3,5 [−4,3; −2,8]* | −3,8* | 0,0 |
| AP50 pedestrian | 54,4 | 54,5 | 55,1 | 55,9 | +0,6* | +1,4* | +0,6* |
| AP50 rider | 27,4 | 26,5 | 31,0 | 28,2 | +4,5* | +1,7 | +3,6* |
| AP50 xe máy | 23,2 | 20,4 | 25,5 | 26,0 | +5,1* | +5,6* | +2,3 |
| AP50 xe đạp | 29,5 | 28,5 | 33,4 | 33,0 | +4,9* | +4,4* | +3,9* |
| AP50 truck | 42,8 | 43,4 | 46,0 | 44,7 | +2,6* | +1,4* | +3,2* |
| AP50 bus | 34,9 | 32,8 | 39,5 | 39,5 | +6,7* | +6,7* | +4,6* |

**mAP50 theo lát cắt:** Targeted r2 cao hơn Random r2 ở **mọi** lát cắt. Ví dụ: có lớp yếu 49,5 so với 46,8, đêm 41,0 so với 38,3, thời tiết xấu 43,4 so với 42,2, cao tốc 38,7 so với 37,8.

**Đọc kết quả vòng 2:**
1. **Ngưỡng thành công số 1 đã đạt ngay sau vòng 2.** Recall lớp yếu của Targeted hơn Random **+4,3 điểm**, khoảng tin cậy [+2,6; +6,2] không chứa 0. Vấn đề độ tin cậy thấp ở vòng 1 đã tự hết khi có thêm ảnh lớp yếu.
2. **Ngưỡng 2 và 3 cũng đạt:** mAP tổng không tụt (+2,7 so với Random), không lát cắt nào tụt so với Random, và Targeted cao hơn M0 (+2,1 mAP50).
3. **Khoảng cách với Random nới rộng** từ +1,2 (vòng 1) lên +2,7 (vòng 2), một phần vì **Random vòng 2 lại tụt** (43,8 so với 44,7 ở vòng 1). Lý do có thể là dao động ngẫu nhiên giữa các lần train. Nhánh Random seed 43 trong plan được dùng để đo mức dao động này; sau vòng 3, nhóm quyết định không chạy (mục 12.4).
4. **Targeted vẫn ngang Oracle** dù không nhìn nhãn, và còn hơn Oracle ở recall lớp yếu (32,8 so với 29,2).
5. **Pedestrian:** AP tăng nhẹ (+0,6), nhưng recall ở ngưỡng 0,25 thấp hơn Random 3,5 điểm. Random vòng 2 có recall pedestrian cao bất thường (53,8). Cần theo dõi ở vòng 3.

### 9.4 Chuẩn bị vòng 3

**Điểm yếu trên dev của Targeted vòng 2:**

| Nhóm | Tỉ lệ sót | Sót khi vật ≥ 32 px | Lỗi vượt | Thay đổi |
|---|---:|---:|---:|---|
| pedestrian | 54,5% | 35,1% | 188 | Giảm nhẹ (vòng 1: 210) |
| truck + bus | 57,0% | 49,6% | 110 | Giảm nhẹ (vòng 1: 124) |
| lớp yếu gộp | 57,0% | 43,9% | 34 | **Giảm rõ** (vòng 1: 52; sót khi vật to 56,8% → 43,9%) |
| lớp yếu ban đêm | 81,5% | 78,3% | 12 (27 vật) | Vẫn nặng nhất |

**Điểm yếu chốt cho vòng 3 (nhóm chọn 09/12):** pedestrian và truck/bus. Đây là đúng 2 nhóm sửa được có lỗi vượt cao nhất trên dev. Lớp yếu đã giảm sót rõ nên vòng này không nhắm vào nữa. Nhờ vậy vòng 3 kiểm tra luôn được một câu hỏi: lớp yếu có giữ được mức đã đạt khi không còn được ưu tiên không.

Phương án "lớp yếu ban đêm" (nhóm sót nặng nhất, 82%) để dành cho một thí nghiệm riêng ở Bước 9. Lý do: dev chỉ có 27 vật và test chỉ có 243 vật thuộc nhóm này, nên khó đo được tác dụng.

### 9.5 Vòng 3 · Điểm yếu: pedestrian và truck/bus

**500 ảnh mỗi nhánh chọn được:** Nguồn: [results/NHAT_KY_VONG_LAP.md](../results/NHAT_KY_VONG_LAP.md).

| Nhánh | Vật | Pedestrian* | Xe máy | Rider | Xe đạp | Truck | Bus | Ảnh đêm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 8.862 | – | 23 | 36 | 57 | 206 | 93 | 228 |
| **Targeted** | 11.875 | – | 17 | 44 | 86 | **516** | **219** | 124 |
| Oracle | 13.673 | – | 27 | 61 | 133 | 660 | 242 | 107 |

*Nhật ký không đếm riêng pedestrian. Lần này Targeted gom truck/bus gấp khoảng 2,5 lần Random, còn lớp yếu chỉ tương đương Random vì vòng này không nhắm vào lớp yếu.

Có một sự cố khi chạy: nhánh Random vòng 3 tắt đột ngột ở epoch 2, không có thông báo lỗi. Có thể do driver hoặc do thiếu bộ nhớ trên Windows. Nhóm chạy lại cùng lệnh, script giữ nguyên 500 ảnh đã chọn và train lại nhánh này từ đầu, nên kết quả vẫn tái lập được.

**Kết quả trên test sau vòng 3** (4.500 ảnh có nhãn mỗi nhánh; bootstrap ghép cặp 300 lần): Bảng đầy đủ: [results/so_sanh_vong3.md](../results/so_sanh_vong3.md).

| Chỉ số | M0 | Random r3 | **Targeted r3** | Oracle r3 | Targeted − Random | Oracle − Random | Targeted − M0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mAP50 tổng (9 lớp) | 44,3 | 45,2 | **47,0** | 46,5 | **+1,9** [+1,1; +2,7]* | +1,4* | **+2,7** [+1,9; +3,4]* |
| mAP50 lớp yếu | 26,7 | 27,1 | **30,4** | 29,9 | **+3,3** [+1,1; +5,5]* | +2,8* | **+3,7** [+1,8; +5,5]* |
| mAP50 truck + bus | 38,9 | 40,3 | **42,6** | 41,7 | +2,3* | +1,3* | +3,7* |
| **Recall@0,25 vật lớp yếu** (chỉ số chính) | 29,8 | 25,7 | **31,3** | 31,5 | **+5,6** [+3,6; +8,2]* | +5,8* | +1,5 [−0,3; +3,3] |
| AP50 pedestrian | 54,4 | 54,5 | **56,8** | 55,9 | **+2,3** [+1,7; +3,0]* | +1,4* | +2,3* |
| Recall@0,25 pedestrian | 50,2 | 49,0 | 50,3 | 50,0 | +1,3* | +0,9 | +0,1 |
| AP50 rider | 27,4 | 27,6 | 30,6 | 28,8 | +3,1 | +1,2 | +3,2* |
| AP50 xe máy | 23,2 | 22,2 | 25,0 | 26,4 | +2,8 | +4,2* | +1,8 |
| AP50 xe đạp | 29,5 | 31,5 | 35,4 | 34,5 | +3,9* | +3,0* | +5,9* |
| AP50 truck | 42,8 | 45,1 | 45,6 | 44,9 | +0,5 | −0,1 | +2,8* |
| AP50 bus | 34,9 | 35,6 | 39,6 | 38,4 | +4,0* | +2,8* | +4,6* |

**Đọc kết quả vòng 3:**
1. **Nhắm vào pedestrian có tác dụng ngay:** AP pedestrian của Targeted tăng **+1,7 so với vòng 2** (có ý nghĩa thống kê) và hơn Random +2,3. Tác dụng phụ ở vòng 1–2 (pedestrian tụt) đã được sửa.
2. **Lớp yếu không bị "quên"** khi thôi được nhắm vào: mAP lớp yếu giữ 30,4 (vòng 2: 30,0). Recall@0,25 giảm nhẹ 1,5 điểm, nhưng mức giảm này không có ý nghĩa thống kê.
3. **Truck/bus đã chững lại:** nhắm thêm một vòng không tăng tiếp (−0,2 so với vòng 2). Nhóm này có vẻ đã tới giới hạn của cách thêm ảnh ở quy mô này.

### 9.6 Tổng hợp 3 vòng

![Đường học 3 nhánh](img/step7_duong_hoc.png)
*mAP50 tổng, mAP50 lớp yếu và recall lớp yếu theo số ảnh có nhãn. Targeted (xanh) tăng đều qua từng vòng. Random (xám) dao động quanh mức M0.*

**Đối chiếu ngưỡng thành công đã chốt ở Bước 0** (so ở vòng 3):

| Ngưỡng | Yêu cầu | Kết quả | Đạt? |
|---|---|---|---|
| 1. Recall lớp yếu, Targeted so với Random | ≥ +3 điểm, khoảng tin cậy không chứa 0 | **+5,6** [+3,6; +8,2] | **Đạt** |
| 2a. mAP50 tổng không tụt quá 0,5 so với Random | ≥ −0,5 | **+1,9** | **Đạt** |
| 2b. Không lát cắt nào tụt quá 1 điểm so với Random | ≥ −1 ở mọi lát cắt | Targeted ≥ Random ở cả 13 lát cắt | **Đạt** |
| 3. Targeted cuối hơn M0 | mAP50 tổng > M0 | **+2,7** [+1,9; +3,4] | **Đạt** |

**Tiết kiệm công gán nhãn:** sau **vòng 1** (chỉ thêm 500 ảnh), Targeted đã có mAP50 45,9 và mAP lớp yếu 28,7. Cả hai đều **cao hơn Random sau vòng 3** (thêm 1.500 ảnh: 45,2 và 27,1). Nói cách khác, chọn ảnh theo điểm yếu cho kết quả tốt hơn khi chỉ cần **khoảng 1/3 số ảnh phải gán nhãn**.

**Targeted (không nhìn nhãn) ngang hoặc hơn Oracle (nhìn nhãn) ở cả 3 vòng.** Lý do có thể là Oracle chấm độ khó bằng FN + 0,5 FP, nên ưu tiên ảnh đông nhiều vật (270 so với 203 ảnh đông ở vòng 3), giống thiên lệch của đợt trước. Còn phần "không chắc chắn" của Targeted dựa trên độ tin cậy và độ lệch khi lật ảnh, nên ít phụ thuộc số vật hơn.

**Những điểm cần nói thẳng:**
- **Random dao động khá mạnh giữa các vòng** (44,7 → 43,8 → 45,2). Một phần khoảng cách Targeted − Random có thể đến từ dao động này. Khoảng tin cậy chỉ đo độ bất định do **ảnh test**, không đo độ bất định do **ngẫu nhiên khi train**. Nhánh Random seed 43 sẽ đo được phần này, nhưng nhóm đã quyết định không chạy (lý do ở mục 12.4).
- **Targeted chọn ít ảnh đêm** (90–124 so với khoảng 200 của Random). Lớp yếu ban đêm vẫn bị sót khoảng 80%.
- **Recall lớp yếu so với M0 chỉ +1,5**, chưa có ý nghĩa thống kê. Sau khi train tiếp, model kém tự tin hơn với lớp yếu ở ngưỡng 0,25, dù AP vẫn tăng (+3,7).
- **Mọi số liệu trên đều đo trên tập test.** Kết quả cuối cùng cần được xác nhận một lần trên tập **holdout** niêm phong (Bước 8).

**Vì sao dừng ở 3 vòng.** Nhóm quyết định không train thêm vòng 4 và 5, vì:
1. Cả 4 ngưỡng thành công đã đạt, có ý nghĩa thống kê, nên 2 vòng nữa không đổi được kết luận.
2. Mức tăng mỗi vòng của Targeted đang nhỏ dần: mAP50 +1,6, rồi +0,6, rồi +0,5. Truck/bus đã chững lại ở vòng 3.
3. Mỗi vòng tốn khoảng 55 phút máy và thêm 1.500 ảnh gán nhãn (500 cho mỗi nhánh). Thời gian đó dùng cho Bước 8 và Bước 9 có ích hơn.
4. Hai điểm yếu còn lại, lớp yếu ban đêm và vật rất nhỏ, không sửa được bằng cách chọn thêm ảnh theo cách hiện tại, nên được chuyển sang Bước 9.

### 9.7 Bảng tham số và số liệu đầy đủ từng vòng

**Tham số chung, giữ nguyên ở mọi vòng và mọi nhánh:** Nguồn: [configs/config.yaml](../configs/config.yaml).

| Nhóm | Tham số | Giá trị |
|---|---|---|
| Ngân sách | Ảnh mới mỗi vòng | 500 (pool 20.000 ảnh, nhãn ẩn) |
| | Số vòng | 3 → tổng 1.500 ảnh mới, mỗi nhánh kết thúc với 4.500 ảnh có nhãn |
| Chia 500 ảnh (Targeted, Oracle) | Điểm yếu / không chắc chắn / ngẫu nhiên | 300 (150 cho mỗi điểm yếu) / 150 / 50 |
| Chấm điểm ảnh, Targeted | Điểm yếu | Tổng độ tự tin của các hộp dự đoán thuộc lớp điểm yếu (conf ≥ 0,05) |
| | Không chắc chắn | Trung bình top-10 hộp của ½ × (entropy độ tự tin + (1 − IoU giữa ảnh gốc và ảnh lật)) |
| Chấm điểm ảnh, Oracle | Điểm yếu / độ khó | Số vật thật thuộc lớp điểm yếu / FN + 0,5 FP ở conf 0,25 |
| Đa dạng | Lọc ứng viên | Lấy top 4 × k theo điểm, rồi chọn k ảnh trải đều bằng k-center trên đặc trưng của model. Mỗi tầng (thời điểm × thời tiết × mật độ) tối đa 40% |
| Train mỗi vòng | Khởi tạo | best.pt của chính nhánh đó ở vòng trước (vòng 1: M0) |
| | Dữ liệu | Toàn bộ ảnh đã có nhãn: base 3.000 + mọi ảnh đã chọn |
| | Epoch / optimizer | 12 / AdamW |
| | lr0 / lrf / warmup / lịch lr | 0,0003 / 0,1 / 1 epoch / cosine |
| | Tắt mosaic | 3 epoch cuối |
| | Ảnh / batch / workers | 960 px / 16 / 4 |
| | Chọn checkpoint | Tốt nhất trên dev (fitness = 0,9 mAP50-95 + 0,1 mAP50) |
| | Seed | 42, deterministic |
| Chấm | Test / dev | 5.000 / 1.000 ảnh, IoU 0,5, mAP tính trên 9 lớp (bỏ lớp train) |
| | Khoảng tin cậy | Bootstrap ghép cặp theo ảnh, 300 lần |

**Số liệu từng vòng:** Nguồn: [results/NHAT_KY_VONG_LAP.md](../results/NHAT_KY_VONG_LAP.md) và [results/so_sanh_vong3.md](../results/so_sanh_vong3.md).

| Vòng | Điểm yếu (Targeted, Oracle) | Nhánh | Ảnh có nhãn | Vật lớp yếu / truck+bus / ảnh đêm trong 500 ảnh chọn | Thời gian chọn + train | Epoch tốt nhất | Dev mAP50 | **Test mAP50** | Test mAP50 lớp yếu | Test recall lớp yếu |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| 0 | – | M0 | 3.000 | – | 47 phút (60 epoch) | 46 | 47,3 | 44,3 | 26,7 | 29,8 |
| 1 | lớp yếu + truck/bus | Random | 3.500 | 112 / 290 / 200 | 0 + 13 phút | 9 | 48,1 | 44,7 | 27,0 | 26,7 |
| | | **Targeted** | 3.500 | 540 / 845 / 90 | 6 + 12 phút | 9 | 48,4 | **45,9** | 28,7 | 27,7 |
| | | Oracle | 3.500 | 706 / 1.009 / 80 | 1 + 12 phút | 9 | 48,0 | 45,4 | 28,5 | 28,7 |
| 2 | lớp yếu + pedestrian | Random | 4.000 | 98 / 322 / 189 | 0 + 14 phút | 6 | 47,7 | 43,8 | 25,1 | 28,5 |
| | | **Targeted** | 4.000 | 510 / 448 / 96 | 5 + 14 phút | 7 | 49,8 | **46,5** | 30,0 | 32,8 |
| | | Oracle | 4.000 | 631 / 468 / 107 | 6 + 14 phút | 9 | 49,8 | 46,4 | 29,1 | 29,2 |
| 3 | pedestrian + truck/bus | Random | 4.500 | 116 / 299 / 228 | 0 + 16 phút | 8 | 47,5 | 45,2 | 27,1 | 25,7 |
| | | **Targeted** | 4.500 | 147 / 735 / 124 | 5 + 15 phút | 12 | 49,6 | **47,0** | 30,4 | 31,3 |
| | | Oracle | 4.500 | 221 / 902 / 107 | 7 + 15 phút | 7 | 49,5 | 46,5 | 29,9 | 31,5 |

Dev mAP50 lấy từ Ultralytics (10 lớp, tính cả lớp train), còn test mAP50 tính bằng `eval_slices.py` (9 lớp), nên hai cột không so trực tiếp với nhau được. Tổng thời gian máy chạy cho 3 vòng khoảng 2 giờ 40 phút.

**Thành phần ảnh được chọn:**

![Thành phần ảnh được chọn](img/step7_thanh_phan_anh.png)
*Ở vòng nhắm lớp yếu (vòng 1–2), Targeted gom được khoảng 5 lần số vật lớp yếu so với Random. Ở vòng nhắm truck/bus (vòng 1 và 3), Targeted gom được khoảng 2,5–3 lần. Ở mọi vòng, Targeted và Oracle chọn chỉ khoảng một nửa số ảnh đêm so với Random.*

**AP từng lớp qua các vòng:**

![AP theo lớp](img/step7_ap_theo_lop.png)
*Lớp được nhắm vào (nền xanh) tăng ngay trong vòng đó: rider và bus ở vòng 1, xe máy ở vòng 2, pedestrian ở vòng 3. Sau đó các lớp này giữ mức khi thôi được nhắm. Random dao động quanh mức M0.*

**Chênh lệch theo lát cắt ở vòng 3:**

![Chênh lệch theo lát cắt](img/step7_lat_cat.png)
*Targeted hơn Random ở cả 13 lát cắt. Hơn nhiều nhất ở các lát có lớp yếu (khoảng +3 điểm), ít nhất ở đêm, cao tốc, bình minh/hoàng hôn và ảnh thưa (khoảng +0,3–0,4). Đây cũng là những tình huống mà Targeted ít chọn ảnh.*

## 10. Bước 8 · Xác nhận trên holdout

**Cách làm:** holdout gồm 5.000 ảnh val, được chia tầng giống hệt test và **niêm phong** từ Bước 2. Trong suốt Bước 5–7, không quyết định nào dựa trên holdout. Ở bước này, chỉ 4 model cuối (M0, Random r3, Targeted r3, Oracle r3) được chấm, **mỗi model một lần**, cùng cách chấm như test. Kết quả được ghi nguyên như chạy ra. Bảng đầy đủ: [results/so_sanh_holdout.md](../results/so_sanh_holdout.md).

| Chỉ số (holdout) | M0 | Random r3 | **Targeted r3** | Oracle r3 | Targeted − Random | Targeted − M0 | Oracle − Random |
|---|---:|---:|---:|---:|---:|---:|---:|
| mAP50 tổng (9 lớp) | 45,6 | 46,6 | **48,9** | 47,6 | **+2,3** [+1,7; +3,1]* | **+3,3** [+2,6; +4,0]* | +1,0* |
| mAP50 lớp yếu | 28,7 | 29,7 | **33,7** | 31,1 | **+4,0** [+2,2; +6,2]* | **+5,1** [+3,3; +7,1]* | +1,3 |
| mAP50 truck + bus | 42,1 | 43,3 | **46,6** | 45,4 | +3,3* | +4,5* | +2,1* |
| **Recall@0,25 vật lớp yếu** | 31,0 | 26,1 | **31,4** | 30,0 | **+5,4** [+3,5; +7,7]* | +0,5 | +3,9* |
| AP50 pedestrian | 54,0 | 54,3 | 55,8 | 55,8 | +1,6* | +1,8* | +1,5* |
| AP50 rider | 28,1 | 28,5 | 33,0 | 29,1 | +4,4* | +4,8* | +0,6 |
| AP50 xe máy | 24,9 | 27,9 | 30,7 | 27,3 | +2,8 | +5,9* | −0,6 |
| AP50 xe đạp | 33,0 | 32,7 | 37,4 | 36,8 | +4,7* | +4,5* | +4,1* |
| AP50 truck | 43,9 | 46,0 | 47,4 | 47,4 | +1,4* | +3,5* | +1,4* |
| AP50 bus | 40,4 | 40,6 | 45,8 | 43,4 | +5,3* | +5,4* | +2,8* |

**mAP50 theo lát cắt (holdout):**

| Lát cắt | M0 | Random r3 | Targeted r3 | Oracle r3 | Targeted − Random |
|---|---:|---:|---:|---:|---:|
| Tổng thể | 45,6 | 46,6 | 48,9 | 47,6 | +2,3 |
| Có lớp yếu | 48,0 | 48,3 | 51,8 | 50,3 | +3,5 |
| Có xe máy | 47,6 | 47,3 | 51,2 | 49,2 | +3,9 |
| Thời tiết xấu | 42,0 | 43,2 | 47,0 | 45,2 | +3,8 |
| Bình minh/hoàng hôn | 44,8 | 44,1 | 48,4 | 45,5 | +4,3 |
| Cao tốc | 40,2 | 40,8 | 43,9 | 42,2 | +3,1 |
| Ảnh đông | 44,9 | 46,0 | 48,5 | 46,6 | +2,5 |
| Ảnh nhiều vật nhỏ | 40,7 | 41,9 | 43,5 | 42,5 | +1,6 |
| Ảnh thưa | 46,2 | 46,7 | 48,5 | 48,3 | +1,8 |
| **Đêm** | 43,1 | 44,7 | 44,5 | 44,7 | **−0,2** |

![Test và holdout](img/step8_test_holdout.png)
*So sánh test và holdout. Lưu ý: trục dọc không bắt đầu từ 0, để dễ nhìn chênh lệch. Trên holdout, Targeted vẫn đứng đầu, và cách biệt với Random còn lớn hơn trên test (mAP50 +2,3 so với +1,9; mAP50 lớp yếu +4,0 so với +3,3).*

**Đối chiếu ngưỡng thành công trên holdout:**

| Ngưỡng | Test | Holdout | Đạt? |
|---|---|---|---|
| 1. Recall lớp yếu Targeted − Random ≥ +3, khoảng tin cậy không chứa 0 | +5,6 [+3,6; +8,2] | **+5,4** [+3,5; +7,7] | **Đạt** |
| 2a. mAP50 tổng không tụt quá 0,5 so với Random | +1,9 | **+2,3** | **Đạt** |
| 2b. Không lát cắt nào tụt quá 1 điểm so với Random | Thấp nhất +0,3 (đêm) | Thấp nhất **−0,2** (đêm) | **Đạt** |
| 3. Targeted cuối hơn M0 | +2,7 | **+3,3** [+2,6; +4,0] | **Đạt** |

**Vì sao holdout chỉ được chấm một lần.** Test đã được xem sau mỗi vòng, nên các quyết định (chọn điểm yếu, dừng ở 3 vòng) có thể vô tình "hợp" với test. Holdout là tập chưa ai nhìn, nên nó cho biết kết quả có còn đúng trên dữ liệu mới không. Nếu chấm holdout nhiều lần rồi chỉnh tiếp theo kết quả, holdout sẽ trở thành một tập test thứ hai và mất giá trị kiểm chứng. Vì vậy Bước 9 chỉ chấm trên test.

**Kết luận Bước 8:** kết quả trên holdout **khẳng định** kết quả trên test. Cả 4 ngưỡng đều đạt, khoảng cách còn lớn hơn một chút. Điểm duy nhất Targeted không hơn Random là lát cắt **đêm** (−0,2, trong giới hạn cho phép). Điều này khớp với thiên lệch đã thấy từ vòng 1: Targeted chỉ chọn khoảng một nửa số ảnh đêm so với Random.

## 11. Bước 9 · Augmentation ban đêm và cắt ô vật nhỏ

Sau Bước 8 còn hai điểm yếu mà vòng lặp chọn ảnh chưa sửa được (mục 12.4):
- **Lớp yếu ban đêm** vẫn bị sót khoảng 80%.
- **Vật < 16 px** vẫn bị sót khoảng 68%.

Bước 9 thử hai cách xử lý riêng cho hai điểm yếu này. Cả hai đều xuất phát từ **model Targeted vòng 3** (`targeted_r3`), không gán nhãn thêm ảnh nào, và được chấm trên **test** như Bước 7. Holdout đã dùng một lần ở Bước 8 nên không mở lại.

### 11.1 Bước 9a · Giả lập ảnh đêm khi train

**Ý tưởng.** Ảnh đêm có ít lớp yếu, nên ta "biến" một phần ảnh ngày thành ảnh đêm ngay lúc train. Model khi đó thấy xe máy, xe đạp, rider trong điều kiện tối nhiều hơn. Đây là dạng "image augment station" mà mentor gợi ý.

**Cách biến ảnh ngày thành ảnh đêm.** Mỗi ảnh **không phải ảnh đêm** trong batch có xác suất 50% bị biến đổi như sau:

| Phép biến đổi | Mục đích | Tham số |
|---|---|---|
| Giảm sáng theo gamma rồi nhân hệ số | Ảnh tối đi, vùng tối tối hơn nhiều so với vùng sáng | gamma 1,8–3,2; hệ số 0,35–0,65 |
| Ngả màu xanh | Giống màu ảnh đêm thật | kênh đỏ ×0,85, lục ×0,95, lam ×1,12 |
| Vệt lóa đèn | Giống đèn pha, đèn đường | 2–8 đốm sáng vàng, bán kính 6–36 px, ở 70% phía trên ảnh |
| Nhiễu cảm biến | Ảnh đêm thường bị nhiễu hạt | nhiễu Gauss, độ lệch 0,01–0,04 |

Nhãn giữ nguyên, vì vị trí vật không đổi. Dưới đây là ví dụ ảnh sau khi biến đổi:

![Ví dụ giả lập đêm](img/step9_night_preview.jpg)

Ảnh giả lập trông khá giống ảnh đêm: tối, ngả xanh, có đốm lóa. Tuy vậy, các đốm lóa vẫn hơi "giả", và ảnh giả lập không có đèn hậu, đèn xe hay mặt đường phản quang như ảnh đêm thật.

**Thiết kế thí nghiệm có đối chứng.** Train thêm vài epoch thì model có thể tốt lên chỉ vì được train lâu hơn. Để tách tác dụng của augmentation, ta train **hai model giống hệt nhau**, chỉ khác có hay không có giả lập đêm:

| | Đối chứng (`ctrl`) | Giả lập đêm (`night_aug`) |
|---|---|---|
| Xuất phát | `targeted_r3/best.pt` | `targeted_r3/best.pt` |
| Dữ liệu | Base + 1.500 ảnh Targeted đã chọn (4.500 ảnh) | Giống hệt |
| Số epoch | 8 | 8 |
| Optimizer, lr, ảnh, batch, seed | AdamW, lr0 3e-4, 960 px, batch 16, seed 42 (như Bước 7) | Giống hệt |
| Giả lập đêm | Không | Có, xác suất 0,5 với ảnh không phải đêm |

**Kết quả trên test:** Bảng đầy đủ: [results/so_sanh_buoc9.md](../results/so_sanh_buoc9.md).

| Chỉ số (%) | Targeted r3 | Đối chứng | Giả lập đêm | Giả lập − Đối chứng |
|---|---:|---:|---:|---:|
| mAP50 tổng | 47,0 | 47,0 | 46,9 | −0,2 [−0,7; +0,4] |
| mAP50 ảnh đêm | 41,4 | 41,2 | 40,6 | −0,6 |
| mAP50 ảnh ngày | 48,6 | 48,7 | 48,5 | −0,2 |
| Recall lớp yếu ban đêm | 22,6 | 21,4 | 19,8 | −1,6 |
| Recall lớp yếu ban ngày | 33,4 | 31,8 | 30,3 | −1,5 |
| Recall mọi vật ban đêm | 62,0 | 62,3 | 61,1 | −1,2 |
| mAP50 lớp yếu | 30,4 | 30,7 | 30,1 | −0,6 |
| dev mAP50 (epoch cuối) | – | 49,3 | 49,9 | +0,6 |

Khoảng trong ngoặc là khoảng tin cậy 95% bằng bootstrap ghép cặp trên ảnh test. Khoảng này chứa 0, nên chênh lệch **không có ý nghĩa thống kê**.

**Kết luận 9a: kết quả âm.** Giả lập đêm **không giúp** ảnh đêm, cũng không giúp lớp yếu ban đêm, và còn kém đối chứng một chút trên test. Trên dev, nó lại hơn 0,6 điểm. Kết quả trái chiều và nhỏ như vậy cho thấy augmentation này không có tác dụng rõ. Lý do có thể là:
1. **Ảnh đêm thật đã chiếm khoảng 40% dữ liệu.** Model không thiếu ảnh tối nói chung, nên thêm ảnh tối giả không mang lại thông tin mới.
2. **Ảnh giả lập khác ảnh đêm thật.** Đêm thật có đèn xe, đèn hậu, phản quang và nhòe chuyển động. Giảm sáng cả ảnh không tạo ra được những đặc điểm này.
3. **Điểm yếu nằm ở việc thiếu mẫu, không ở ánh sáng.** Lớp yếu ban đêm bị sót vì có quá ít xe máy, xe đạp, rider ban đêm để học, và những vật này thường nhỏ, mờ. Biến ảnh ngày thành đêm không tạo thêm vật lớp yếu mới.

Bài học: muốn sửa "lớp yếu ban đêm" thì cần **thêm ảnh đêm thật có lớp yếu**, ví dụ chọn ảnh theo thẻ "đêm" kết hợp độ không chắc chắn trong vòng lặp active learning, thay vì giả lập.

### 11.2 Bước 9b · Cắt ảnh thành ô khi dự đoán

**Ý tưởng.** Vật < 16 px bị sót vì độ phân giải: khi ảnh được thu về 960 px, vật nhỏ chỉ còn vài điểm ảnh. Nếu cắt ảnh thành các ô nhỏ hơn rồi phóng từng ô lên 960 px, vật nhỏ sẽ to hơn trong mắt model. Cách này chỉ đổi lúc **dự đoán**, không cần train lại.

**Cách làm:**
1. Dự đoán trên **cả ảnh** như bình thường (để bắt vật to).
2. Cắt ảnh 1280×720 thành **4 ô 768×432** (lưới 2×2, các ô chồng lên nhau 256 px theo chiều ngang và 144 px theo chiều dọc). Mỗi ô được phóng lên 960 px, tức vật to lên khoảng **1,25 lần** so với khi dự đoán cả ảnh ở 960 px, và **1,67 lần** so với ở 768 px.
3. Dự đoán trên từng ô, đổi tọa độ hộp về ảnh gốc.
4. **Bỏ hộp bị cắt dở:** hộp nằm sát mép trong của ô (trong 4 px) thường là vật bị cắt đôi, nên bỏ đi. Ô bên cạnh hoặc ảnh đầy đủ sẽ có hộp nguyên của vật đó.
5. **Gộp:** ghép hộp từ cả ảnh và 4 ô, rồi dùng NMS theo từng lớp (IoU 0,6) để bỏ hộp trùng.

Model vẫn là `targeted_r3/best.pt`, không đổi gì.

![Cắt ảnh thành ô](img/so_do_cat_o.png)

**Kết quả trên test:** Bảng đầy đủ: [results/so_sanh_buoc9.md](../results/so_sanh_buoc9.md).

| Chỉ số (%) | Targeted r3 (cả ảnh) | + Cắt ô 2×2 | Chênh lệch |
|---|---:|---:|---:|
| **mAP50 tổng** | 47,0 | **51,2** | **+4,2** [+3,4; +5,0] |
| mAP50 ảnh đêm | 41,4 | 42,7 | +1,3 |
| mAP50 ảnh ngày | 48,6 | 54,0 | +5,4 |
| Recall vật < 16 px | 31,1 | **52,4** | **+21,3** |
| Recall vật 16–32 px | 58,7 | 69,7 | +11,0 |
| Recall vật ≥ 32 px | 80,7 | 84,6 | +3,9 |
| Recall lớp yếu ban đêm | 22,6 | 30,5 | +7,9 |
| Recall lớp yếu ban ngày | 33,4 | 44,0 | +10,6 |
| Recall mọi vật ban đêm | 62,0 | 70,5 | +8,5 |
| mAP50 lớp yếu | 30,4 | 32,8 | +2,4 |
| AP50 đèn giao thông | 56,7 | 61,0 | +4,3 |
| AP50 biển báo | 58,8 | 64,7 | +5,9 |
| AP50 pedestrian | 56,8 | 62,7 | +5,9 |
| Precision ở ngưỡng 0,25 | 67,5 | 58,4 | −9,1 |
| Số dự đoán sai ở ngưỡng 0,25 | 28.083 | 48.129 | +71% |

![Kết quả Bước 9](img/step9_ket_qua.png)

**Kết luận 9b: tác dụng lớn và rõ ràng.**
- mAP50 tăng **+4,2 điểm**, gần gấp đôi mức Targeted hơn Random sau 3 vòng (+1,8 trên test). Khoảng tin cậy nằm hẳn trên 0.
- Recall vật < 16 px tăng từ 31% lên **52%**. Đây chính là điểm yếu "do độ phân giải" mà Bước 6 đã tách ra và kết luận là không sửa được bằng cách thêm ảnh.
- Đèn giao thông, biển báo và pedestrian, ba lớp có nhiều vật nhỏ, đều tăng 4–6 điểm AP.
- Lớp yếu ban đêm cũng được lợi: recall từ 22,6% lên 30,5%, nhiều hơn hẳn so với giả lập đêm.

**Cái giá phải trả:**
1. **Chậm hơn khoảng 5 lần** khi dự đoán, vì mỗi ảnh phải chạy model 5 lần (cả ảnh và 4 ô).
2. **Nhiều dự đoán sai hơn ở ngưỡng 0,25:** precision giảm từ 67,5% xuống 58,4%, số dự đoán sai tăng 71%. Phóng to ô làm model "thấy" vật ở những chỗ không có. mAP vẫn tăng vì các dự đoán sai này thường có độ tin cậy thấp, nhưng nếu dùng thực tế thì cần **nâng ngưỡng tin cậy**, hoặc chọn ngưỡng riêng cho từng lớp trên dev.

Nếu ứng dụng cần chạy nhanh (ví dụ trên xe, thời gian thực), có thể chỉ cắt ô cho phần giữa ảnh, nơi vật ở xa thường xuất hiện, hoặc train model ở độ phân giải cao hơn.

### 11.3 Tổng kết Bước 9

| Cách làm | Nhắm vào | Kết quả | Chi phí | Đánh giá |
|---|---|---|---|---|
| 9a · Giả lập đêm khi train | Lớp yếu ban đêm | mAP50 −0,2 so với đối chứng, không có ý nghĩa thống kê | 8 epoch train | **Không dùng** |
| 9b · Cắt ô 2×2 khi dự đoán | Vật nhỏ | mAP50 **+4,2**, recall vật < 16 px **+21** | Dự đoán chậm ~5 lần, precision −9 | **Nên dùng** khi không cần chạy thời gian thực |

Hai kết quả này cùng củng cố bài học ở Bước 6: phải **phân loại đúng nguyên nhân** của lỗi trước khi sửa. Lỗi do **độ phân giải** thì sửa bằng cách tăng độ phân giải (cắt ô), và tác dụng rất lớn. Lỗi do **thiếu mẫu** thì phải thêm mẫu thật; giả lập ánh sáng không thay được.

## 12. Kết luận

### 12.1 Trả lời câu hỏi của dự án

> *Nếu mỗi vòng tìm điểm yếu của model rồi chọn đúng ảnh cho điểm yếu đó, model có tốt lên nhanh hơn chọn ngẫu nhiên không?*

**Có.** Với cùng 1.500 ảnh gán nhãn thêm, chọn theo điểm yếu **mà không cần nhìn nhãn** (Targeted) cho kết quả trên holdout như sau:
- mAP50 **48,9%**, so với 46,6% của Random và 45,6% của M0.
- mAP50 lớp yếu **33,7%**, so với 29,7% của Random và 28,7% của M0.
- Đạt cả 4 ngưỡng thành công đã chốt trước khi train, trên cả test lẫn holdout.

Chỉ sau **1 vòng** (thêm 500 ảnh), Targeted đã vượt Random sau **3 vòng** (thêm 1.500 ảnh), tức chỉ cần gán nhãn khoảng **1/3 số ảnh**.

### 12.2 So với đợt trước

| | Đợt trước | Bản này |
|---|---|---|
| Chọn ảnh | Dùng nhãn thật (FN + 0,5 FP), một lần | **Không dùng nhãn**, 3 vòng, nhắm điểm yếu tìm trên dev |
| Fine-tune so với M0 | **Kém đi** (mAP50 0,326 → 0,316) | **Tốt lên** (+3,3 trên holdout) |
| Chọn so với ngẫu nhiên | Không đạt ngưỡng | Đạt cả 4 ngưỡng |
| Bằng chứng | Hard subset (thiên lệch theo M0) | 16 lát cắt chốt trước, khoảng tin cậy, holdout niêm phong |

Những thay đổi tạo nên khác biệt: ảnh 960 px; M0 train tới hội tụ; train tiếp trên **toàn bộ** dữ liệu đã có nhãn với cùng optimizer và lr nhỏ; chia tập theo tầng; chọn điểm yếu theo kiểu "thiếu mẫu" thay vì theo kiểu "ảnh đông".

### 12.3 Bài học về cách chọn điểm yếu

- **Không phải lỗi nào cũng sửa được bằng cách thêm ảnh.** Vật < 16 px, vật bị che, đèn và biển báo bị sót vì độ phân giải. Lớp hiếm như rider, xe máy, xe đạp, truck, bus bị sót **ngay cả khi vật to**, đó mới là lỗi do thiếu mẫu. Tách hai loại này ra (Bước 6) là bước quyết định.
- **Vòng lặp phản ứng đúng với điểm yếu được chọn:** lớp được nhắm thì tăng ngay trong vòng đó (rider và bus ở vòng 1, xe máy ở vòng 2, pedestrian ở vòng 3), rồi giữ mức khi thôi được nhắm.
- **Targeted ngang hoặc hơn Oracle.** Nhìn nhãn mà vẫn chấm độ khó theo kiểu đếm lỗi thì lại thiên về ảnh đông.

### 12.4 Hạn chế

1. **Chỉ có một lần train cho mỗi nhánh (seed 42).** Random dao động khoảng 1,4 điểm giữa các vòng (44,7 → 43,8 → 45,2). Khoảng tin cậy chỉ tính độ bất định do ảnh test, không tính độ bất định do ngẫu nhiên khi train. Nhánh Random seed 43 đã được **cân nhắc và bỏ qua**, vì các kết luận chính không phụ thuộc vào nó: Targeted hơn M0 không liên quan tới Random, và Targeted sau 1 vòng đã hơn Random sau 3 vòng. Tuy vậy, con số "+2,3 so với Random" nên được hiểu là ước lượng.
2. **Thiên lệch ít ảnh đêm.** Targeted chỉ chọn khoảng một nửa số ảnh đêm so với Random. Lát cắt đêm là nơi duy nhất Targeted không hơn Random, và lớp yếu ban đêm vẫn bị sót khoảng 80%.
3. **Recall lớp yếu so với M0 chỉ tăng +0,5** (holdout), dù AP tăng +5,1. Sau khi train tiếp, model kém tự tin hơn với lớp yếu ở ngưỡng 0,25. Nếu dùng thực tế, nên chọn lại ngưỡng riêng cho từng lớp.
4. **Lỗi do độ phân giải chưa được xử lý.** Vật < 16 px vẫn bị sót khoảng 68%.
5. **Gán nhãn là mô phỏng:** nhãn pool đã có sẵn, chỉ được "mở" khi ảnh được chọn. Thực tế còn tốn công và có sai sót khi gán nhãn.

### 12.5 Hướng tiếp theo

Bước 9 đã thử hai hướng (mục 11): **cắt ô** cho vật nhỏ có tác dụng lớn (+4,2 mAP50), còn **giả lập đêm** không có tác dụng. Từ đó, các hướng tiếp theo nên là:
- **Dùng cắt ô khi dự đoán**, kèm ngưỡng tin cậy riêng cho từng lớp chọn trên dev để bù phần precision bị giảm. Nếu cần nhanh, chỉ cắt ô ở vùng giữa ảnh.
- **Lớp yếu ban đêm:** thêm ảnh đêm **thật** có lớp yếu, bằng một vòng active learning chọn ảnh theo thẻ "đêm" kết hợp độ không chắc chắn. Không dùng giả lập ánh sáng.
- **Train ở độ phân giải cao hơn** (ví dụ 1280 px) hoặc train trên ô cắt, để model quen với vật nhỏ ngay từ lúc học, thay vì chỉ cắt ô lúc dự đoán.
- **Domain adaptation** ("domain adas station") theo hướng học đặc trưng chung cho ngày và đêm, thay vì chỉ đổi màu ảnh.

## Phụ lục A · Số ảnh từng tầng của cả 5 tập

Nguồn: [results/SPLIT.md](../results/SPLIT.md).

| Thời điểm · thời tiết | Mật độ | Kho train | % | base | dev | pool | Kho val | % | test | holdout |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ngày · tốt | thưa (≤10) | 4.446 | 6,36% | 191 | 64 | 1.273 | 610 | 6,10% | 305 | 305 |
| Ngày · tốt | vừa (11–25) | 13.551 | 19,40% | 582 | 194 | 3.879 | 1.969 | 19,69% | 984 | 985 |
| Ngày · tốt | đông (>25) | 6.272 | 8,98% | 269 | 90 | 1.796 | 863 | 8,63% | 431 | 432 |
| Ngày · xấu | thưa (≤10) | 1.193 | 1,71% | 51 | 17 | 342 | 181 | 1,81% | 91 | 90 |
| Ngày · xấu | vừa (11–25) | 3.012 | 4,31% | 129 | 43 | 862 | 455 | 4,55% | 228 | 227 |
| Ngày · xấu | đông (>25) | 1.241 | 1,78% | 53 | 18 | 355 | 188 | 1,88% | 94 | 94 |
| Ngày · không rõ | thưa (≤10) | 1.500 | 2,15% | 64 | 22 | 429 | 201 | 2,01% | 100 | 101 |
| Ngày · không rõ | vừa (11–25) | 3.656 | 5,23% | 157 | 52 | 1.047 | 512 | 5,12% | 256 | 256 |
| Ngày · không rõ | đông (>25) | 1.994 | 2,85% | 86 | 29 | 571 | 314 | 3,14% | 157 | 157 |
| Đêm · tốt | thưa (≤10) | 6.338 | 9,07% | 272 | 91 | 1.814 | 912 | 9,12% | 456 | 456 |
| Đêm · tốt | vừa (11–25) | 13.402 | 19,18% | 576 | 192 | 3.836 | 1.899 | 18,99% | 950 | 949 |
| Đêm · tốt | đông (>25) | 3.265 | 4,67% | 140 | 47 | 935 | 486 | 4,86% | 243 | 243 |
| Đêm · xấu | thưa (≤10) | 1.145 | 1,64% | 49 | 16 | 328 | 145 | 1,45% | 73 | 72 |
| Đêm · xấu | vừa (11–25) | 2.864 | 4,10% | 123 | 41 | 820 | 347 | 3,47% | 174 | 173 |
| Đêm · xấu | đông (>25) | 515 | 0,74% | 22 | 7 | 148 | 74 | 0,74% | 37 | 37 |
| Đêm · không rõ | thưa (≤10) | 222 | 0,32% | 10 | 3 | 63 | 31 | 0,31% | 16 | 15 |
| Đêm · không rõ | vừa (11–25) | 189 | 0,27% | 8 | 3 | 54 | 25 | 0,25% | 13 | 12 |
| Đêm · không rõ | đông (>25) | 31 | 0,04% | 1 | 0 | 9 | 10 | 0,10% | 5 | 5 |
| Bình minh/hoàng hôn · tốt | thưa (≤10) | 729 | 1,04% | 31 | 10 | 209 | 123 | 1,23% | 61 | 62 |
| Bình minh/hoàng hôn · tốt | vừa (11–25) | 2.130 | 3,05% | 92 | 31 | 609 | 326 | 3,26% | 163 | 163 |
| Bình minh/hoàng hôn · tốt | đông (>25) | 862 | 1,23% | 37 | 12 | 247 | 135 | 1,35% | 67 | 68 |
| Bình minh/hoàng hôn · xấu | thưa (≤10) | 142 | 0,20% | 6 | 2 | 41 | 22 | 0,22% | 11 | 11 |
| Bình minh/hoàng hôn · xấu | vừa (11–25) | 453 | 0,65% | 20 | 6 | 130 | 68 | 0,68% | 34 | 34 |
| Bình minh/hoàng hôn · xấu | đông (>25) | 184 | 0,26% | 8 | 3 | 52 | 40 | 0,40% | 20 | 20 |
| Bình minh/hoàng hôn · không rõ | thưa (≤10) | 85 | 0,12% | 4 | 1 | 24 | 17 | 0,17% | 8 | 9 |
| Bình minh/hoàng hôn · không rõ | vừa (11–25) | 275 | 0,39% | 12 | 4 | 79 | 29 | 0,29% | 14 | 15 |
| Bình minh/hoàng hôn · không rõ | đông (>25) | 167 | 0,24% | 7 | 2 | 48 | 18 | 0,18% | 9 | 9 |
| **Tổng** | | **69.863** | 100% | **3.000** | **1.000** | **20.000** | **10.000** | 100% | **5.000** | **5.000** |

## Phụ lục B · File và script

| File | Nội dung |
|---|---|
| [`docs/KE_HOACH.md`](KE_HOACH.md) | Kế hoạch chi tiết |
| [`configs/config.yaml`](../configs/config.yaml) | Cấu hình đã chốt (Bước 0) |
| [`scripts/bdd_stream.py`](../scripts/bdd_stream.py) | Đọc file nhãn lớn theo từng phần |
| [`scripts/step1_profile.py`](../scripts/step1_profile.py) | Bước 1: khảo sát |
| [`scripts/step2_split.py`](../scripts/step2_split.py) | Bước 2–3: chia tập, đếm lát cắt |
| [`scripts/step4_yolo.py`](../scripts/step4_yolo.py) | Bước 4: nhãn YOLO, danh sách ảnh, giấu nhãn pool |
| [`scripts/step5_train_m0.py`](../scripts/step5_train_m0.py) | Bước 5: train M0, ghi TIEN_DO.md |
| [`scripts/eval_slices.py`](../scripts/eval_slices.py) | Bước 6/8: chấm theo lát cắt, khoảng tin cậy |
| [`scripts/al_round.py`](../scripts/al_round.py) | Bước 7: một vòng active learning (chọn ảnh, mở nhãn, train, chấm) |
| [`scripts/compare_rounds.py`](../scripts/compare_rounds.py) | So sánh nhanh các model, khoảng tin cậy ghép cặp |
| [`results/NHAT_KY_VONG_LAP.md`](../results/NHAT_KY_VONG_LAP.md) | Nhật ký từng vòng, từng nhánh |
| `data/prepared/al/<nhánh>/r<vòng>/` | Danh sách ảnh đã chọn, thành phần, data.yaml từng vòng |
| `runs/al/<nhánh>_r<vòng>/` | Model từng vòng (Targeted cuối: `targeted_r3/weights/best.pt`) |
| [`results/so_sanh_vong1.md`](../results/so_sanh_vong1.md), [`results/so_sanh_vong2.md`](../results/so_sanh_vong2.md), [`results/so_sanh_vong3.md`](../results/so_sanh_vong3.md) | Bảng so sánh sau từng vòng trên test |
| [`results/so_sanh_holdout.md`](../results/so_sanh_holdout.md) | Bảng so sánh trên holdout (Bước 8) |
| [`results/so_sanh_buoc9.md`](../results/so_sanh_buoc9.md) | Bảng so sánh Bước 9 trên test |
| [`results/eval/report_test_m0.md`](../results/eval/report_test_m0.md) | Báo cáo đầy đủ M0 trên test |
| `data/prepared/STEP4.md` | Thống kê nhãn YOLO (Bước 4) |
| `results/profile.csv` | Mỗi ảnh một dòng: thuộc tính và số vật |
| [`results/SPLIT.md`](../results/SPLIT.md), `results/splits/*.txt` | Kết quả chia và danh sách ảnh từng tập |
| [`results/slices.csv`](../results/slices.csv), `results/slices_test/*.txt` | Số liệu và danh sách ảnh từng lát cắt |
| [`results/samples/*.jpg`](../results/samples/) | Ảnh mẫu 27 tầng |
| [`scripts/step9a_night_aug.py`](../scripts/step9a_night_aug.py) | Bước 9a: train đối chứng và train có giả lập đêm (8 epoch) |
| [`scripts/step9b_tiles.py`](../scripts/step9b_tiles.py) | Bước 9b: dự đoán cả ảnh + 4 ô, gộp bằng NMS |
| `runs/step9/{ctrl,night_aug}/` | Model Bước 9a |
| [`scripts/relocate_paths.py`](../scripts/relocate_paths.py) | Cập nhật đường dẫn tuyệt đối trong `data/prepared` khi đổi thư mục |
| `models/{m0,random_r3,targeted_r3,oracle_r3}.pt` | 4 model cuối, dùng để chấm holdout ở Bước 8 |
| `runs/` | Toàn bộ lần train (M0: `m0_full/`, các vòng: `al/<nhánh>_r<vòng>/`); không đưa lên git |
