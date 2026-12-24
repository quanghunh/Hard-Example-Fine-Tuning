# M35 · Kế hoạch: Active learning theo điểm yếu

> **Ghi chú:** đây là kế hoạch lập **trước khi làm**. Một số chi tiết (Colab, notebook, tên file) đã thay đổi trong lúc thực hiện. Kết quả cuối cùng và các điểm khác kế hoạch xem trong [BAO_CAO.md](BAO_CAO.md).

**Phiên bản:** 1.1 (đã điền số thật Bước 1–3) · **Ngày:** 08/12/2026
**Dựa trên:** kết quả đợt trước (`bao_cao/BAO_CAO_M35.md`), góp ý của nhóm và mentor, ghi chú ý tưởng của nhóm, `active_learning/ACTIVE_LEARNING_M35.md`

> **Trạng thái (09/12/2026):** đã xong Bước 0–3 (cấu hình, khảo sát, chia tập, lát cắt test). Bước tiếp theo: Bước 4 (chuyển nhãn sang YOLO và xếp ảnh vào từng tập).

---

## Mục lục

1. [Tóm tắt một trang](#1-tóm-tắt-một-trang)
2. [Đợt trước dạy ta điều gì](#2-đợt-trước-dạy-ta-điều-gì)
3. [Khái niệm dùng trong kế hoạch](#3-khái-niệm-dùng-trong-kế-hoạch)
4. [Dữ liệu đang có](#4-dữ-liệu-đang-có)
5. [Toàn cảnh quy trình](#5-toàn-cảnh-quy-trình)
6. [Các bước triển khai chi tiết](#6-các-bước-triển-khai-chi-tiết)
7. [Cách chọn ảnh mỗi vòng (giải thích kỹ)](#7-cách-chọn-ảnh-mỗi-vòng-giải-thích-kỹ)
8. [Kế hoạch train trong vòng lặp](#8-kế-hoạch-train-trong-vòng-lặp)
9. [Đánh giá và ngưỡng thành công](#9-đánh-giá-và-ngưỡng-thành-công)
10. [Thời gian và tài nguyên](#10-thời-gian-và-tài-nguyên)
11. [Rủi ro và cách xử lý](#11-rủi-ro-và-cách-xử-lý)
12. [Danh sách việc cần làm và file sẽ tạo](#12-danh-sách-việc-cần-làm-và-file-sẽ-tạo)
13. [Những điểm còn mở](#13-những-điểm-còn-mở)

---

## 1. Tóm tắt một trang

**Câu hỏi chính của dự án:**
> Nếu mỗi vòng ta biết model đang yếu ở đâu rồi chọn đúng ảnh để gán nhãn cho điểm yếu đó, thì model có tốt lên nhanh hơn so với chọn ảnh ngẫu nhiên không? Tiết kiệm được bao nhiêu công gán nhãn?

**Năm thay đổi lớn so với đợt trước:**

| # | Đợt trước | Dự án này |
|---|---|---|
| 1 | Chia dữ liệu ngẫu nhiên, không xem kho có gì | **Khảo sát toàn bộ 80.000 ảnh trước**, rồi chia theo nhóm (tầng) để tập nào cũng đại diện |
| 2 | Pool 7.000 ảnh | **Pool 20.000 ảnh**, đủ nhiều lựa chọn cho lớp yếu |
| 3 | Chọn ảnh 1 lần, dùng nhãn thật để chọn | **Active learning 3 vòng**, mỗi vòng tìm điểm yếu rồi chọn ảnh **khi chưa biết nhãn** |
| 4 | Fine-tune trên 1.000 ảnh, lr nhảy đột ngột, bị quên | Train tiếp trên **toàn bộ** ảnh đã có nhãn, cùng optimizer, có warmup; ảnh 960 px |
| 5 | Hard subset chọn bằng lỗi của M0 (thiên vị) | **Test 5.000 ảnh chia theo tình huống** (lát cắt), định nghĩa bằng nhãn thật, chốt trước; thêm **holdout 5.000 ảnh** mở một lần cuối |

**Ba nhánh so sánh** (cùng số ảnh, cùng cách train, chỉ khác cách chọn ảnh):

| Nhánh | Chọn ảnh thế nào | Vai trò |
|---|---|---|
| **Random** | Ngẫu nhiên từ pool | Đối chứng |
| **Targeted** (nhánh chính) | Theo điểm yếu + độ không chắc của model, **không dùng nhãn** | Phương pháp của nhóm |
| **Oracle** | Theo điểm yếu nhưng **được nhìn nhãn thật** | Mức trần: "nếu biết trước đáp án thì tốt đến đâu" |

**Kết quả cần trình bày cuối đợt:** đường cong mAP theo số ảnh và theo số hộp của 3 nhánh; bảng kết quả theo từng tình huống trên test, kèm khoảng tin cậy; nhật ký "vòng nào phát hiện điểm yếu gì, xử lý ra sao, kết quả thế nào"; và con số "tiết kiệm bao nhiêu ảnh gán nhãn".

---

## 2. Đợt trước dạy ta điều gì

| Phát hiện đợt trước | Con số | Hệ quả cho dự án này |
|---|---|---|
| Model sót nhiều nhất ở vật nhỏ | 78% vật bị sót nhỏ hơn 32 px; vật nhỏ sót 71% | Tăng ảnh lên **960 px** ngay từ M0. Đây là cách sửa gốc, không chỉ thêm ảnh |
| Lớp yếu gần như không có dữ liệu | Recall rider 17%, xe máy 12%, xe đạp 21%; base chỉ có khoảng 130 xe máy (ước tính) | Vòng lặp phải **tìm thêm ảnh có lớp yếu** trong pool lớn |
| Đêm, thời tiết không khó hơn | Hệ số đêm 1,00, mưa 1,03 | Không ưu tiên đêm/thời tiết, nhưng vẫn giữ lát cắt để theo dõi |
| Điểm khó gần như chỉ đo độ đông của ảnh | Tương quan 0,90 với số vật | Cách chấm điểm mới phải **không cộng dồn theo số vật**; báo cáo cả theo số hộp |
| Fine-tune bị quên ngay epoch 1 | lr nhảy ~25 lần, đổi optimizer, không warmup | Cùng optimizer với M0, lr nhỏ, có warmup, train trên toàn bộ dữ liệu đã có |
| M0 chưa hội tụ | mAP vẫn tăng ở epoch 20 | Train M0 tới khi hội tụ (dừng sớm theo dev) |
| M_hard sót ít hơn nhưng báo nhầm nhiều hơn | +405 vật tìm đúng, +882 hộp báo nhầm | Mỗi lần chọn ảnh giữ một phần **ảnh thưa**; theo dõi lát cắt "ảnh thưa" |
| Hard subset chọn bằng lỗi M0 | — | Thay bằng test theo lát cắt, định nghĩa bằng nhãn thật |

---

## 3. Khái niệm dùng trong kế hoạch

| Thuật ngữ | Nghĩa đơn giản |
|---|---|
| **Active learning** | Train theo vòng: model tự chỉ ra ảnh nào đáng gán nhãn nhất, ta gán nhãn đúng những ảnh đó, train lại, lặp lại |
| **Pool** | Kho ảnh "chưa có nhãn". Với BDD, nhãn thật có sẵn nhưng ta **giấu** đi, chỉ "mở" nhãn của ảnh được chọn, coi như vừa thuê người gán |
| **Ngân sách** | Số ảnh được gán nhãn mỗi vòng (đề xuất 500) |
| **Dev** | Tập nhỏ có nhãn để **tìm điểm yếu** và chọn checkpoint. Không dùng test cho việc này |
| **Test** | Tập để **báo cáo** kết quả. Không dùng để quyết định gì |
| **Holdout** | Tập "niêm phong", chỉ chạy **một lần** với model cuối để xác nhận |
| **Tầng (stratum)** | Nhóm ảnh cùng kiểu, ví dụ "đêm · trời đẹp · ảnh đông". Chia theo tầng là giữ tỉ lệ các nhóm giống nhau giữa các tập |
| **Lát cắt (slice)** | Một tình huống để kiểm thử, ví dụ "ảnh có xe máy", "vật nhỏ", "ảnh thưa". Định nghĩa bằng nhãn thật nên giống nhau cho mọi model |
| **Điểm yếu** | Lát cắt có nhiều **lỗi vượt mức** nhất trên dev (công cụ `hard_case_analysis.py` đã tính được) |
| **Oracle** | Cách chọn ảnh được phép nhìn nhãn thật. Chỉ dùng làm mức trần để so sánh |
| **Image augmentation** | Biến đổi ảnh khi train (lật, ghép, dán vật...) để model thấy nhiều biến thể mà không cần gán nhãn thêm |
| **Domain adaptation** | Giúp model học ở "miền" này (vd ảnh ngày) chạy tốt ở "miền" khác (vd ảnh đêm, đường Việt Nam) |

---

## 4. Dữ liệu đang có

Đã kiểm tra ngày 08/12/2026 trên máy của nhóm (`data\bdd100k\`):

| Phần | Ảnh | Nhãn | Ghi chú |
|---|---:|---:|---|
| train | 70.000 (14 thư mục con × 5.000) | 69.863 | 137 ảnh không có nhãn, sẽ bỏ qua |
| val | 10.000 (2 thư mục con × 5.000) | 10.000 | Khớp đủ |
| test của BDD | Không có | — | Không cần: BDD không công bố nhãn tập này |

- File nhãn: `labels\bdd100k_labels_images_train.json` (1,45 GB) và `labels\bdd100k_labels_images_val.json` (208 MB).
- Mỗi ảnh có thẻ **thời tiết, cảnh, thời điểm**; mỗi vật có **lớp, hộp, bị che, bị cắt mép**.
- Kết quả đợt trước còn trên Drive (`m35/m35_data.zip`, `runs/`, `outputs/`) để so sánh.

---

## 5. Toàn cảnh quy trình

```mermaid
flowchart TD
    S0["Bước 0 · Chốt cấu hình<br/>+ ngưỡng thành công"] --> S1["Bước 1 · Khảo sát 80.000 ảnh"]
    S1 --> S2["Bước 2 · Chia tập theo tầng<br/>base · dev · pool · test · holdout"]
    S2 --> S3["Bước 3 · Chốt bộ lát cắt test"]
    S3 --> S4["Bước 4 · Đóng gói dữ liệu lên Drive"]
    S4 --> S5["Bước 5 · Train M0 (960 px, tới hội tụ)"]
    S5 --> S6["Bước 6 · Đánh giá M0 + tìm điểm yếu đầu tiên"]
    S6 --> L
    subgraph L["Bước 7 · Vòng lặp active learning (3 vòng × 500 ảnh × 3 nhánh)"]
        direction LR
        A["Tìm điểm yếu<br/>trên dev"] --> B["Chọn 500 ảnh<br/>từ pool"] --> C["Mở nhãn"] --> D["Train tiếp"] --> E["Đánh giá<br/>dev + test"] --> A
    end
    L --> S8["Bước 8 · Đánh giá cuối + holdout"]
    S8 --> S9["Bước 9 (tùy chọn) · Augmentation / Domain adaptation"]
    S9 --> S10["Bước 10 · Báo cáo"]
```

---

## 6. Các bước triển khai chi tiết

Mỗi bước ghi rõ: **mục đích → cách làm → đầu ra → kiểm tra trước khi sang bước sau.**

### Bước 0 · Chốt cấu hình (trước khi chạy bất cứ gì)

**Mục đích:** ghi lại mọi lựa chọn trước khi thấy kết quả, để không "đặt luật sau khi xem đáp án".

**Cách làm:** tạo file [`configs/config.yaml`](../configs/config.yaml) với các giá trị dưới đây (nhóm sửa nếu muốn). **Đã tạo ngày 09/12/2026.**

| Tham số | Giá trị đề xuất | Lý do |
|---|---|---|
| Model | YOLO11n, pretrained COCO | Giống đợt trước, vừa T4 |
| Độ phân giải | 960 px | 78% vật bị sót < 32 px; 640 px làm vật còn < 16 px |
| Kích thước tập | base 3.000 · dev 1.000 · pool 20.000 · test 5.000 · holdout 5.000 | Xem Bước 2 |
| Ngân sách | 500 ảnh/vòng × 3 vòng = 1.500 ảnh | Đủ 4 điểm trên đường cong, vừa sức Colab |
| Chia ngân sách nhánh Targeted | 300 nhắm điểm yếu · 150 không chắc chắn · 50 ngẫu nhiên | Xem mục 7 |
| Số điểm yếu nhắm mỗi vòng | 2 | Tập trung, dễ giải thích |
| Optimizer | AdamW cho cả M0 và các vòng | Tránh lỗi đổi optimizer của đợt trước |
| M0 | tối đa 60 epoch, dừng sớm sau 10 epoch không cải thiện trên dev | Đảm bảo hội tụ |
| Mỗi vòng | 12 epoch, lr0 0,0003, warmup 1 epoch, cosine | Xem mục 8 |
| Ngưỡng ghép hộp | IoU ≥ 0,5, cùng lớp | Giống đợt trước |
| Ngưỡng conf khi đếm lỗi | 0,25 cho mọi model | So sánh công bằng |
| Seed | 42 (Random chạy thêm seed 43) | Đo độ dao động |
| Ngưỡng thành công | Xem mục 9 | |

**Kiểm tra:** cả nhóm đọc và đồng ý file cấu hình.

### Bước 1 · Khảo sát dữ liệu ("kho có những loại ảnh nào")

**Mục đích:** trả lời góp ý số 1: trước khi chia phải biết kho có gì.

**Cách làm:** chạy [`scripts/step1_profile.py`](../scripts/step1_profile.py) trên 2 file nhãn (đọc từng phần, không nạp cả file vào RAM). Script chỉ đọc nhãn, không cần GPU.

- Với mỗi ảnh, tính: thời tiết, thời điểm, cảnh, số vật, số vật nhỏ (< 32 px), số vật rất nhỏ (< 16 px), số vật bị che, số vật mỗi lớp, có lớp yếu hay không.
- Gom thành bảng phân bố và bảng chéo, ví dụ thời điểm × mật độ.
- Ghép ảnh mẫu của từng tầng thành lưới để **nhìn bằng mắt**.

**Đầu ra:** `PROFILE.md` (bảng phân bố), `profile.csv` (mỗi ảnh một dòng), `samples/*.jpg` (ảnh mẫu từng tầng).

**Kiểm tra:** con số khớp với bài báo BDD (khoảng 53% ảnh ngày, 40% đêm; xe máy khoảng 0,2% số vật...). Nhóm xem lưới ảnh mẫu và ghi vài nhận xét vào báo cáo.

**Kết quả (đã chạy ngày 09/12/2026, script [`scripts/step1_profile.py`](../scripts/step1_profile.py), khoảng 3 phút):**

| Chỉ số | Giá trị |
|---|---|
| Ảnh có nhãn | 79.863 (train 69.863 + val 10.000); 137 ảnh train không có nhãn, bỏ qua |
| Số vật (10 lớp) | 1.472.300, trung bình 18,4 vật/ảnh (ít nhất 3, nhiều nhất 91) |
| Thời điểm | Ngày 52,6% · Đêm 39,9% · Bình minh/hoàng hôn 7,3% · Không rõ 0,2% |
| Thời tiết | Quang 53,5% · U ám 12,5% · **Không rõ 11,6%** · Tuyết 7,9% · Mưa 7,3% · Ít mây 7,0% · Sương mù 0,2% |
| Cảnh | Phố 62,1% · Cao tốc 24,9% · Dân cư 11,7% · Khác 1,3% |
| Mật độ | Thưa (≤ 10 vật) 22,6% · Vừa (11–25) 56,5% · Đông (> 25) 20,9% |
| Vật nhỏ < 32 px | 55,2% số vật (< 16 px: 20,6%) |
| Vật bị che | 47,3% |
| Lớp | car 55,4% · traffic sign 18,7% · traffic light 14,5% · pedestrian 7,1% · truck 2,3% · bus 0,9% · bicycle 0,56% · rider 0,35% · **motorcycle 0,23%** (3.454 vật) · train 0,01% |

Kết quả khớp với bài báo BDD. Ảnh mẫu từng ô nằm ở [`results\samples\`](../results/samples/) (27 file, mỗi file 8 ảnh kèm số vật).

> Lưu ý kỹ thuật: file nhãn train 1,45 GB cần khoảng 8 GB RAM để đọc một lần. Máy ảo trên máy của nhóm chỉ có khoảng 4 GB, nên script sẽ được sửa để **đọc từng phần**, hoặc chạy trên Colab (12 GB RAM).

### Bước 2 · Chia tập theo tầng

**Mục đích:** mọi tập đều có đủ các loại ảnh với tỉ lệ giống kho; pool đủ lớn để tìm lớp yếu.

**Tầng** = thời điểm (ngày / đêm / bình minh-hoàng hôn) × thời tiết (tốt / xấu / không rõ) × mật độ (thưa ≤ 10 vật / vừa 11–25 / đông > 25), tổng cộng **27 tầng**.

> **Thay đổi so với bản đầu của plan (18 ô):** khảo sát cho thấy **11,6% ảnh không có thẻ thời tiết** ("undefined"). Không thể xếp chúng vào "tốt" hay "xấu", nên thời tiết có 3 nhóm: tốt (quang, ít mây, u ám), xấu (mưa, tuyết, sương mù), không rõ. Thời điểm "không rõ" chỉ có 172 ảnh (0,2%) nên gộp vào "ngày". Kết quả: 3 × 3 × 3 = 27 ô.

#### 2.1 "Chia theo tầng, giữ tỉ lệ tự nhiên" nghĩa là gì: ví dụ có số

"Tỉ lệ tự nhiên" nghĩa là kho có bao nhiêu phần trăm ảnh mỗi loại thì mỗi tập cũng lấy đúng bấy nhiêu phần trăm. Ví dụ đơn giản, chỉ xét thời điểm, dùng số của bài báo BDD:

| Loại | Trong kho BDD | Tỉ lệ | base (× 3.000) | dev (× 1.000) | test (× 5.000) |
|---|---:|---:|---:|---:|---:|
| Ngày | 52.511 | 52,5% | 1.575 | 525 | 2.626 |
| Đêm | 39.986 | 40,0% | 1.199 | 400 | 1.999 |
| Bình minh / hoàng hôn | 7.285 | 7,3% | 219 | 73 | 364 |
| Không rõ | 218 | 0,2% | 7 | 2 | 11 |
| **Tổng** | 100.000 | | **3.000** | **1.000** | **5.000** |

#### 2.2 Vì sao chia theo nhiều yếu tố mà không chỉ theo thời điểm

**Chia theo một yếu tố thì chỉ yếu tố đó được đảm bảo.** Ở bảng trên, base chắc chắn có đúng 1.199 ảnh đêm. Nhưng trong 1.199 ảnh đó, bao nhiêu ảnh đông, bao nhiêu ảnh trời mưa vẫn là may rủi: kho có thể có 30% ảnh đêm là ảnh đông mà lần bốc lại ra 35%.

Điều này quan trọng vì **mật độ ảnh ảnh hưởng mạnh tới kết quả**. Ở đợt trước, ảnh thưa (1–5 vật) bị sót 42%, còn ảnh đông (> 30 vật) bị sót 59%. Nếu test lỡ có nhiều ảnh đông hơn kho, điểm của model thấp đi mà không phải vì model kém. Nếu dev và test lệch nhau về mật độ, điểm yếu tìm được trên dev có thể không đúng trên test.

**Các ô khóa cả 3 yếu tố cùng lúc.** Hình dung một bảng: hàng là thời điểm × thời tiết, cột là mật độ (bảng dưới rút gọn 6 hàng; bản thật có thêm 3 hàng "thời tiết không rõ", thành 27 ô):

| | Thưa (≤ 10 vật) | Vừa (11–25) | Đông (> 25) |
|---|---|---|---|
| Ngày · trời tốt | ô 1 | ô 2 | ô 3 |
| Ngày · trời xấu | ô 4 | ô 5 | ô 6 |
| Đêm · trời tốt | ô 7 | ô 8 | ô 9 |
| Đêm · trời xấu | ô 10 | ô 11 | ô 12 |
| Bình minh/hoàng hôn · trời tốt | ô 13 | ô 14 | ô 15 |
| Bình minh/hoàng hôn · trời xấu | ô 16 | ô 17 | ô 18 |

"Trời xấu" = mưa, tuyết, sương mù. "Trời tốt" = quang, ít mây, u ám.

Mỗi ô: **số ảnh lấy = (tỉ lệ của ô đó trong kho) × cỡ tập**, rồi chọn ngẫu nhiên (seed cố định) đúng số đó trong ô. Ví dụ **với số thật**: ô "đêm · trời tốt · đông" có 3.265 ảnh, chiếm 4,67% kho train, nên base lấy 4,67% × 3.000 = **140** ảnh, dev lấy **47**, pool lấy **935**. Bên kho val, ô này chiếm 4,86%, nên test lấy **243**. Làm vậy cho cả 27 ô thì mọi tập đều là **bản thu nhỏ của kho** theo cả 3 yếu tố. Phần làm tròn được dồn cho các ô có phần lẻ lớn nhất, để tổng luôn đúng 3.000 (hoặc 1.000, 5.000...).

> **Bảng 27 ô với số thật** cho từng tập: xem mục 2.6.

**Vì sao chọn đúng 3 yếu tố này, không thêm nữa?**
- Đây là 3 thứ biết được cho mọi ảnh (thẻ có sẵn, số vật đếm được), và liên quan tới độ khó hoặc tới lát cắt sẽ báo cáo.
- Không thêm lớp vật hay loại cảnh: càng nhiều yếu tố thì càng nhiều ô, và có ô chỉ còn vài ảnh. Ví dụ cả 100.000 ảnh chỉ có khoảng 181 ảnh sương mù. Ô quá nhỏ thì chia tỉ lệ không còn ý nghĩa. Ngay với 27 ô, đã có ô chỉ 31 ảnh ("đêm · không rõ · đông"); thêm yếu tố nữa sẽ có nhiều ô gần rỗng.

#### 2.3 Chia theo tầng giúp được gì, và không giúp được gì

- Với **tập lớn** (pool 20.000, test 5.000), chia ngẫu nhiên cũng ra tỉ lệ gần đúng, nên chia theo tầng chỉ giúp thêm một chút.
- Lợi ích rõ nhất ở **tập nhỏ và nhóm hiếm**. Ví dụ dev 1.000 ảnh: bốc ngẫu nhiên thì nhóm bình minh (7,3%) có thể ra từ khoảng 57 đến 89 ảnh tùy lần bốc (khoảng 95%); chia theo tầng thì ra đúng 73.
- Lợi ích lớn nhất là **giải thích được**: mỗi tập có bảng thành phần rõ ràng thay vì "ngẫu nhiên seed 42". Hỏi "3.000 ảnh base gồm những gì" thì có bảng trả lời ngay.
- Chia theo tầng **không tự làm model học tốt hơn**. Phần đó do pool lớn hơn và vòng lặp chọn ảnh theo điểm yếu đảm nhận. Chia theo tầng là để các con số so sánh **đáng tin**.

#### 2.4 Các tập

| Tập | Lấy từ | Số ảnh | Dùng để | Cách lấy |
|---|---|---:|---|---|
| **base** | train | 3.000 | Train M0 | Theo tầng, giữ tỉ lệ tự nhiên |
| **dev** | train | 1.000 | Chọn checkpoint, tìm điểm yếu mỗi vòng | Theo tầng |
| **pool** | train | 20.000 | Kho chọn ảnh mỗi vòng (nhãn bị giấu) | Theo tầng |
| **test** | val | 5.000 | Báo cáo mỗi vòng | Theo tầng |
| **holdout** | val | 5.000 | Chỉ chạy một lần cuối | Phần còn lại của val |

**Vì sao base giữ tỉ lệ tự nhiên, không làm giàu lớp yếu ngay từ đầu?** M0 là model "bình thường" làm điểm xuất phát chung. Việc bù điểm yếu là nhiệm vụ của vòng lặp, và nhờ vậy ta đo được vòng lặp đóng góp bao nhiêu.

**Vì sao pool 20.000 mà không lấy hết 65.000 ảnh train còn lại?** Mỗi vòng phải chấm điểm toàn bộ pool, mỗi ảnh hai lần (ảnh gốc và ảnh lật). 20.000 ảnh đã có **918 xe máy, 1.277 rider, 2.065 xe đạp** (số thật), gấp khoảng 7 lần base, mà vẫn chấm xong trong thời gian hợp lý mỗi vòng. 45.863 ảnh train còn lại để dự trữ (`unused_train.txt`).

**Đầu ra:** `splits/base.txt`, `dev.txt`, `pool.txt`, `test.txt`, `holdout.txt` và bảng `SPLIT.md` so tỉ lệ đêm, thời tiết xấu, ảnh đông, lớp yếu giữa các tập.

**Kiểm tra:** không có ảnh trùng giữa các tập (script tự kiểm tra); tỉ lệ các tầng lệch nhau không quá 1–2 điểm phần trăm.

#### 2.5 Vai trò của tập dev

Hình dung: **dev là bài kiểm tra thử**, test là **đề thi thật**, holdout là **đề thi dự phòng còn niêm phong**. Học sinh làm bài kiểm tra thử bao nhiêu lần cũng được để biết mình yếu đâu. Đề thi thật chỉ dùng để chấm điểm, không được dùng để ôn.

Dev có nhãn đầy đủ, **không bao giờ được đưa vào train**, và là nơi duy nhất ta được nhìn kết quả để **ra quyết định**:

| Giai đoạn | Dev dùng để làm gì |
|---|---|
| Train M0 (Bước 5) | Sau mỗi epoch, Ultralytics chấm mAP trên dev → giữ checkpoint tốt nhất (`best.pt`) và **dừng sớm** khi 10 epoch liền không tăng. Giống vai trò của m0val 500 ảnh ở đợt trước, nhưng lớn hơn |
| Sau M0 (Bước 6) | Chạy `hard_case_analysis.py` trên dev → bảng lỗi vượt mức → chọn **2 điểm yếu** cho vòng 1. Tính AP từng lớp trên dev → trọng số lớp cho tín hiệu chọn ảnh |
| Train mỗi vòng (7d) | Chọn checkpoint tốt nhất trong 12 epoch, phát hiện sớm hiện tượng quên (mAP dev tụt ở epoch đầu) |
| Sau mỗi vòng (7a, 7f) | Tìm điểm yếu cho vòng sau; **kiểm tra tụt**: lát cắt nào trên dev tụt quá 1 điểm thì vòng sau bù |
| Điều chỉnh nếu cần | Mọi điều chỉnh (giảm lr, đổi tín hiệu chọn ảnh...) đều dựa trên dev, không dựa trên test |

**Vì sao không dùng test cho các việc này?** Nếu nhìn test để chọn checkpoint hay chọn điểm yếu, ta vô tình "ôn đúng đề thi". Điểm test khi đó đẹp hơn thực tế và không còn khách quan. Tách dev ra thì test chỉ làm một việc: báo cáo.

**Vì sao lấy dev từ train mà không từ val?** Val (10.000 ảnh) đã dành cho test và holdout. Train và val của BDD cùng phân bố, nên dev lấy từ train vẫn đại diện tốt, nhất là khi đã chia theo tầng.

**Công bằng giữa các nhánh:** Random, Targeted và Oracle dùng **cùng một** dev. Riêng nhánh Random dùng dev chỉ để chọn checkpoint, không dùng để chọn ảnh.

**Giới hạn của dev 1.000 ảnh:** khoảng 18.600 vật, đủ để xếp hạng các nhóm lớn (vật nhỏ, bị che, ảnh đông, đêm). Nhưng lớp hiếm chỉ có **50 xe máy, 60 rider, 76 xe đạp**, nằm trong 98 ảnh (số thật sau khi chia), nên kết luận theo **từng** lớp hiếm trên dev còn nhiễu. Vì vậy điểm yếu được xét theo nhóm "lớp yếu" gộp 3 lớp (186 vật). Nếu nhóm muốn chắc hơn, có thể tăng dev lên 2.000 ảnh (lấy bớt từ pool).

#### 2.6 Kết quả chia thật (đã chạy ngày 09/12/2026)

Script: [`scripts/step2_split.py`](../scripts/step2_split.py), seed 42. Danh sách ảnh: `results\splits\` (`base.txt`, `dev.txt`, `pool.txt`, `test.txt`, `holdout.txt`). Không có ảnh trùng giữa các tập (script tự kiểm tra).

**a) Tổng quan:** tỉ lệ đêm, thời tiết xấu, ảnh đông, ảnh thưa của mỗi tập khớp với kho nguồn tới 0,1 điểm phần trăm.

| Tập | Lấy từ | Số ảnh | Số vật | Vật/ảnh | Đêm | Thời tiết xấu | Ảnh đông | Ảnh thưa | Có lớp yếu | Xe máy | Rider | Xe đạp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kho train (nguồn) | train | 69.863 | 1.286.783 | 18.4 | 40.0% | 15.4% | 20.8% | 22.6% | 9.1% | 3.002 | 4.516 | 7.209 |
| base | train | 3.000 | 55.017 | 18.3 | 40.0% | 15.4% | 20.8% | 22.6% | 9.5% | 132 | 209 | 321 |
| dev | train | 1.000 | 18.309 | 18.3 | 40.0% | 15.3% | 20.8% | 22.6% | 9.8% | 50 | 60 | 76 |
| pool | train | 20.000 | 368.259 | 18.4 | 40.0% | 15.4% | 20.8% | 22.6% | 9.1% | 918 | 1.277 | 2.065 |
| Kho val (nguồn) | val | 10.000 | 185.517 | 18.6 | 39.3% | 15.2% | 21.3% | 22.4% | 8.8% | 452 | 649 | 1.007 |
| test | val | 5.000 | 92.901 | 18.6 | 39.3% | 15.2% | 21.3% | 22.4% | 8.8% | 228 | 320 | 520 |
| holdout | val | 5.000 | 92.616 | 18.5 | 39.2% | 15.2% | 21.3% | 22.4% | 8.8% | 224 | 329 | 487 |

**b) Số ảnh từng ô:** đây là bảng trả lời câu hỏi "3.000 ảnh base gồm những ảnh gì".

Mỗi ô ghi: **kho train → base / dev / pool** và **kho val → test / holdout**.

| Thời điểm · thời tiết | Mật độ | Kho train | % | base | dev | pool | Kho val | % | test | holdout |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ngày · tốt | thưa (≤10) | 4.446 | 6.36% | 191 | 64 | 1273 | 610 | 6.10% | 305 | 305 |
| Ngày · tốt | vừa (11–25) | 13.551 | 19.40% | 582 | 194 | 3879 | 1.969 | 19.69% | 984 | 985 |
| Ngày · tốt | đông (>25) | 6.272 | 8.98% | 269 | 90 | 1796 | 863 | 8.63% | 431 | 432 |
| Ngày · xấu | thưa (≤10) | 1.193 | 1.71% | 51 | 17 | 342 | 181 | 1.81% | 91 | 90 |
| Ngày · xấu | vừa (11–25) | 3.012 | 4.31% | 129 | 43 | 862 | 455 | 4.55% | 228 | 227 |
| Ngày · xấu | đông (>25) | 1.241 | 1.78% | 53 | 18 | 355 | 188 | 1.88% | 94 | 94 |
| Ngày · không rõ | thưa (≤10) | 1.500 | 2.15% | 64 | 22 | 429 | 201 | 2.01% | 100 | 101 |
| Ngày · không rõ | vừa (11–25) | 3.656 | 5.23% | 157 | 52 | 1047 | 512 | 5.12% | 256 | 256 |
| Ngày · không rõ | đông (>25) | 1.994 | 2.85% | 86 | 29 | 571 | 314 | 3.14% | 157 | 157 |
| Đêm · tốt | thưa (≤10) | 6.338 | 9.07% | 272 | 91 | 1814 | 912 | 9.12% | 456 | 456 |
| Đêm · tốt | vừa (11–25) | 13.402 | 19.18% | 576 | 192 | 3836 | 1.899 | 18.99% | 950 | 949 |
| Đêm · tốt | đông (>25) | 3.265 | 4.67% | 140 | 47 | 935 | 486 | 4.86% | 243 | 243 |
| Đêm · xấu | thưa (≤10) | 1.145 | 1.64% | 49 | 16 | 328 | 145 | 1.45% | 73 | 72 |
| Đêm · xấu | vừa (11–25) | 2.864 | 4.10% | 123 | 41 | 820 | 347 | 3.47% | 174 | 173 |
| Đêm · xấu | đông (>25) | 515 | 0.74% | 22 | 7 | 148 | 74 | 0.74% | 37 | 37 |
| Đêm · không rõ | thưa (≤10) | 222 | 0.32% | 10 | 3 | 63 | 31 | 0.31% | 16 | 15 |
| Đêm · không rõ | vừa (11–25) | 189 | 0.27% | 8 | 3 | 54 | 25 | 0.25% | 13 | 12 |
| Đêm · không rõ | đông (>25) | 31 | 0.04% | 1 | 0 | 9 | 10 | 0.10% | 5 | 5 |
| Bình minh/hoàng hôn · tốt | thưa (≤10) | 729 | 1.04% | 31 | 10 | 209 | 123 | 1.23% | 61 | 62 |
| Bình minh/hoàng hôn · tốt | vừa (11–25) | 2.130 | 3.05% | 92 | 31 | 609 | 326 | 3.26% | 163 | 163 |
| Bình minh/hoàng hôn · tốt | đông (>25) | 862 | 1.23% | 37 | 12 | 247 | 135 | 1.35% | 67 | 68 |
| Bình minh/hoàng hôn · xấu | thưa (≤10) | 142 | 0.20% | 6 | 2 | 41 | 22 | 0.22% | 11 | 11 |
| Bình minh/hoàng hôn · xấu | vừa (11–25) | 453 | 0.65% | 20 | 6 | 130 | 68 | 0.68% | 34 | 34 |
| Bình minh/hoàng hôn · xấu | đông (>25) | 184 | 0.26% | 8 | 3 | 52 | 40 | 0.40% | 20 | 20 |
| Bình minh/hoàng hôn · không rõ | thưa (≤10) | 85 | 0.12% | 4 | 1 | 24 | 17 | 0.17% | 8 | 9 |
| Bình minh/hoàng hôn · không rõ | vừa (11–25) | 275 | 0.39% | 12 | 4 | 79 | 29 | 0.29% | 14 | 15 |
| Bình minh/hoàng hôn · không rõ | đông (>25) | 167 | 0.24% | 7 | 2 | 48 | 18 | 0.18% | 9 | 9 |
| **Tổng** | | 69.863 | 100% | 3000 | 1000 | 20.000 | 10.000 | 100% | 5.000 | 5.000 |

Cách đọc một dòng, ví dụ "Đêm · tốt · vừa (11–25)": kho train có 13.402 ảnh kiểu này (19,18%), nên base lấy 576, dev 192, pool 3.836. Kho val có 1.899 ảnh (18,99%), nên test lấy 950, holdout 949.

### Bước 3 · Chốt bộ lát cắt test

**Mục đích:** trả lời góp ý số 3: test phải chọn có chủ đích, để kết quả thuyết phục.

**Lát cắt khác với chia tập.** Lát cắt **không phải** một tập ảnh riêng. Nó là một "góc nhìn" lọc ra từ cùng 5.000 ảnh test, và một ảnh có thể thuộc nhiều lát cắt. Ví dụ một ảnh đêm có xe máy và 30 vật thuộc cùng lúc 3 lát cắt "đêm", "lớp yếu" và "ảnh đông". Khi chấm, model chạy **một lần** trên 5.000 ảnh, sau đó ta tính điểm riêng cho từng nhóm ảnh (hoặc từng nhóm vật, với lát cắt "vật nhỏ", "bị che").

Ví dụ cách đọc kết quả (số giả định): trên lát cắt "có xe máy" gồm 250 ảnh test, recall của M0 là 15%, của Random sau 3 vòng là 19%, của Targeted là 27%. Khoảng tin cậy của chênh lệch Targeted − Random là [+4; +12] điểm, không chứa 0, nên kết luận được "nhắm điểm yếu giúp thật".

> **Số ảnh và số vật thật của từng lát cắt** sẽ được điền vào bảng dưới sau Bước 1.

**Nguyên tắc:**
1. Lát cắt định nghĩa **chỉ bằng nhãn thật và thẻ ảnh**, không dựa vào lỗi của model nào, nên mọi model được chấm trên cùng một đề.
2. Chốt **trước khi train**.
3. Mỗi lát cắt cần tối thiểu khoảng 300 ảnh hoặc 500 vật. Lát cắt không đủ thì ghi "chỉ tham khảo".

| Lát cắt | Định nghĩa | Theo dõi điều gì |
|---|---|---|
| Tổng thể | Toàn bộ 5.000 ảnh test | Có quên kiến thức chung không |
| Vật nhỏ | Từng vật < 32 px | Điểm yếu số 1 |
| Ảnh nhiều vật nhỏ | ≥ 60% vật < 32 px | Như trên, ở cấp ảnh |
| Ảnh đông | > 25 vật | Ca khó đợt trước |
| Ảnh thưa | ≤ 10 vật | Bắt lỗi "báo nhầm tăng" |
| Bị che | Từng vật bị che | Hệ số 1,11 ở đợt trước |
| Lớp yếu | Ảnh có rider / xe máy / xe đạp | Điểm yếu số 2 |
| Từng lớp yếu | Ảnh có rider; có xe máy; có xe đạp | Tách riêng từng lớp |
| Đêm | Thẻ "night" | Kiểm chứng lại giả định ban đầu |
| Bình minh / hoàng hôn | Thẻ "dawn/dusk" | Ánh sáng khó |
| Thời tiết xấu | Mưa, tuyết, sương mù | Kiểm chứng lại |
| Cao tốc | Thẻ "highway" | Vật xa, nhỏ |

**Số thật của từng lát cắt** (đã chạy ngày 09/12/2026):

Cấp *ảnh*: số ảnh thỏa điều kiện (kèm số vật trong các ảnh đó). Cấp *vật*: số vật thỏa điều kiện.

| Lát cắt | Cấp | test | holdout | dev |
|---|---|---:|---:|---:|
| Tổng thể | ảnh | 5.000 ảnh (92.901 vật) | 5.000 ảnh (92.616 vật) | 1.000 ảnh (18.309 vật) |
| Vật nhỏ (<32 px) | vật | 51.510 vật | 51.210 vật | 10.175 vật |
| Vật rất nhỏ (<16 px) | vật | 19.077 vật | 19.035 vật | 3.849 vật |
| Vật bị che | vật | 43.758 vật | 43.898 vật | 8.863 vật |
| Ảnh nhiều vật nhỏ (≥60% vật <32 px) | ảnh | 1.933 ảnh (41.196 vật) | 1.950 ảnh (41.473 vật) | 406 ảnh (8.492 vật) |
| Ảnh đông (>25 vật) | ảnh | 1.063 ảnh (35.070 vật) | 1.065 ảnh (34.605 vật) | 208 ảnh (6.758 vật) |
| Ảnh thưa (≤10 vật) | ảnh | 1.121 ảnh (8.024 vật) | 1.121 ảnh (8.110 vật) | 226 ảnh (1.700 vật) |
| Có lớp yếu (rider/xe máy/xe đạp) | ảnh | 441 ảnh (10.920 vật) | 442 ảnh (10.909 vật) | 98 ảnh (2.403 vật) |
| Có rider | ảnh | 261 ảnh (6.603 vật) | 254 ảnh (6.653 vật) | 52 ảnh (1.316 vật) |
| Có xe máy | ảnh | 171 ảnh (3.913 vật) | 163 ảnh (3.622 vật) | 40 ảnh (910 vật) |
| Có xe đạp | ảnh | 289 ảnh (7.603 vật) | 289 ảnh (7.606 vật) | 57 ảnh (1.511 vật) |
| Có bus | ảnh | 614 ảnh (13.406 vật) | 628 ảnh (13.685 vật) | 138 ảnh (2.954 vật) |
| Đêm | ảnh | 1.967 ảnh (32.471 vật) | 1.962 ảnh (32.480 vật) | 400 ảnh (6.497 vật) |
| Bình minh/hoàng hôn | ảnh | 387 ảnh (7.560 vật) | 391 ảnh (7.405 vật) | 71 ảnh (1.424 vật) |
| Thời tiết xấu (mưa/tuyết/sương) | ảnh | 762 ảnh (13.950 vật) | 758 ảnh (13.736 vật) | 153 ảnh (2.694 vật) |
| Cao tốc | ảnh | 1.234 ảnh (18.186 vật) | 1.265 ảnh (18.211 vật) | 244 ảnh (3.595 vật) |

**Nhận xét:**
- Phần lớn lát cắt đủ mẫu (vài trăm tới vài nghìn ảnh, hoặc hàng chục nghìn vật).
- **Từng lớp yếu riêng lẻ chưa đủ 300 ảnh trên test**: có xe máy 171 ảnh (228 xe máy), có rider 261 ảnh (320 rider), có xe đạp 289 ảnh (520 xe đạp). Vì vậy **lát cắt chính là "Có lớp yếu" gộp** (441 ảnh, 1.068 vật lớp yếu); từng lớp riêng chỉ để tham khảo, kèm khoảng tin cậy.
- Lát cắt "vật nhỏ", "vật bị che" tính theo **vật**, nên rất nhiều mẫu (51.510 vật nhỏ trên test).

Cách làm này giống cách ngành ADAS kiểm thử theo **kịch bản**: không chỉ một con số chung mà chấm từng tình huống xe sẽ gặp.

**Đầu ra (đã có):** [`results/slices.csv`](../results/slices.csv) (số ảnh, số vật mỗi lát cắt trên test, holdout, dev) và `results/slices_test/*.txt` (danh sách ảnh mỗi lát cắt trên test).

**Hard subset của đợt trước** vẫn được chạy lại để so với đợt trước, nhưng không còn là bằng chứng chính.

### Bước 4 · Đóng gói dữ liệu lên Drive

**Mục đích:** Colab chỉ đọc được dữ liệu trên Drive. Nếu nhóm train trên PC (mục 10.1) thì vẫn chuyển nhãn và chia thư mục như dưới đây, chỉ bỏ phần đưa lên Drive.

**Cách làm:** trên máy của nhóm, chuyển nhãn sang định dạng YOLO cho đúng 34.000 ảnh đã chia, rồi nén theo từng tập (`base.zip`, `dev.zip`, `pool.zip`, `test.zip`, `holdout.zip`) và đưa lên `MyDrive/m35/data/`. Tổng dung lượng ước tính khoảng 2,3 GB.

- Nhãn của **pool** được lưu **riêng** (`pool_labels.zip`). Notebook chỉ giải nén nhãn của những ảnh đã được chọn. Đây là cách "giấu nhãn" để đảm bảo nhánh Targeted không nhìn thấy đáp án.
- `prepare_data.py` cần sửa 3 chỗ: đọc ảnh trong thư mục con, đọc danh sách tập từ `splits/*.txt`, và đọc file nhãn lớn theo từng phần.

**Kiểm tra:** vẽ hộp lên 10 ảnh ngẫu nhiên của mỗi tập để chắc chuyển đổi đúng; đếm số ảnh và số file nhãn khớp nhau.

### Bước 5 · Train M0

**Cách làm:** YOLO11n pretrained COCO, train trên base 3.000 ảnh, 960 px, AdamW, chọn checkpoint theo dev, dừng sớm khi 10 epoch liên tiếp không cải thiện (tối đa 60 epoch).

**Đầu ra:** `M0.pt`, log train, đường cong mAP theo epoch.

**Kiểm tra:** đường cong mAP trên dev đã đi ngang (hội tụ). Ghi lại thời gian mỗi epoch để ước tính chính xác thời gian các bước sau.

### Bước 6 · Đánh giá M0 và tìm điểm yếu đầu tiên

**Cách làm:**
1. Chạy M0 trên **test**, ra bảng theo từng lát cắt. Đây là "điểm xuất phát" của cả 3 nhánh.
2. Chạy `hard_case_analysis.py` trên **dev** để xếp hạng nhóm lỗi theo lỗi vượt mức.
3. Áp dụng quy tắc chọn điểm yếu (mục 7.2) để ra 2 điểm yếu cho vòng 1.

**Đầu ra:** `results/M0_test_slices.csv`, `weakness/round0.csv`, một dòng đầu tiên trong `NHAT_KY_VONG_LAP.md` (nhật ký).

### Bước 7 · Vòng lặp active learning

Mỗi nhánh (Random, Targeted, Oracle) chạy riêng 3 vòng, **cùng xuất phát từ M0**:

| Vòng | Ảnh đã có nhãn | Thêm | Sau vòng |
|---|---:|---:|---:|
| 1 | 3.000 | +500 | 3.500 |
| 2 | 3.500 | +500 | 4.000 |
| 3 | 4.000 | +500 | 4.500 |

Mỗi vòng gồm 6 bước nhỏ:

```mermaid
flowchart LR
    a["7a · Tìm điểm yếu<br/>(model vòng trước, trên dev)"] --> b["7b · Chọn 500 ảnh<br/>(theo nhánh)"]
    b --> c["7c · Mở nhãn<br/>500 ảnh"]
    c --> d["7d · Train tiếp<br/>trên toàn bộ ảnh có nhãn"]
    d --> e["7e · Đánh giá<br/>dev + test theo lát cắt"]
    e --> f["7f · Ghi nhật ký<br/>+ kiểm tra tụt"]
    f --> a
```

- **7a.** Chạy `hard_case_analysis.py` của model vòng trước trên dev → bảng điểm yếu.
- **7b.** Chọn 500 ảnh từ pool theo cách của nhánh (giải thích kỹ ở mục 7).
- **7c.** Giải nén nhãn đúng 500 ảnh đó từ `pool_labels.zip`, rút 500 ảnh khỏi pool.
- **7d.** Train tiếp từ checkpoint vòng trước (mục 8).
- **7e.** Đánh giá trên dev và test, ra bảng theo lát cắt.
- **7f.** Ghi vào nhật ký: điểm yếu nào được chọn, vì sao, chọn ảnh ra sao (bao nhiêu ảnh có lớp yếu, bao nhiêu ảnh thưa...), kết quả thay đổi thế nào. Nếu một lát cắt **khác** tụt quá 1 điểm so với vòng trước, vòng sau thêm ảnh của lát cắt đó vào phần ngẫu nhiên.

Nhật ký chính là phần trả lời góp ý số 2: "sau mỗi lần train biết model yếu ở đâu và có kế hoạch train điểm yếu đó".

**Lưu tiến độ:** sau mỗi vòng lưu checkpoint, danh sách ảnh đã chọn và bảng điểm lên Drive. Khi Colab bị ngắt, notebook tự chạy tiếp từ vòng dang dở (như notebook đợt trước).

### Bước 8 · Đánh giá cuối

1. Bảng tổng hợp 3 nhánh × 4 thời điểm (M0, vòng 1, 2, 3) × các lát cắt trên test.
2. **Khoảng tin cậy 95%** bằng bootstrap: lấy mẫu lại ảnh test 1.000 lần, tính chênh lệch Targeted − Random. Chênh lệch có khoảng tin cậy không chứa 0 thì mới gọi là "tốt hơn thật".
3. Đường cong mAP50 theo **số ảnh** và theo **số hộp** đã gán nhãn; tính diện tích dưới đường cong (AUC).
4. **Holdout:** chỉ chạy model cuối của mỗi nhánh, một lần duy nhất.
5. Chạy lại Hard subset đợt trước để nối tiếp với báo cáo cũ.

### Bước 9 (tùy chọn) · Augmentation và domain adaptation

Chỉ làm nếu còn thời gian GPU, và cần mentor xác nhận ý của 2 khái niệm.

- **Augmentation:** so M0 mặc định với M0 + dán thêm vật lớp yếu (copy-paste) trên cùng dữ liệu. Nếu có ích thì bật trong vòng nào có điểm yếu là lớp yếu.
- **Domain adaptation ngày → đêm:** train một model chỉ trên ảnh ngày, đo khoảng cách trên lát cắt đêm, rồi thử thu hẹp bằng 300 ảnh đêm: ngẫu nhiên, chọn bằng active learning, hoặc nhãn giả.

### Bước 10 · Báo cáo

Cấu trúc báo cáo: (1) khảo sát dữ liệu và cách chia; (2) bộ test lát cắt; (3) M0 mới so với M0 đợt trước; (4) nhật ký vòng lặp; (5) đường cong và bảng kết quả kèm khoảng tin cậy; (6) kết luận theo ngưỡng đã chốt; (7) hạn chế và hướng tiếp.

---

## 7. Cách chọn ảnh mỗi vòng (giải thích kỹ)

### 7.1 Nguyên tắc chung

- Nhánh **Targeted không được đọc nhãn của pool.** Nó chỉ được dùng: ảnh, thẻ ảnh (thời tiết, thời điểm, cảnh) và dự đoán của model. Thẻ ảnh được phép dùng vì gắn thẻ ảnh rẻ hơn rất nhiều so với vẽ hộp từng vật.
- Mọi nhánh chọn **đúng 500 ảnh** mỗi vòng, từ cùng một pool (đã trừ ảnh nhánh đó chọn ở vòng trước).
- Không cộng dồn điểm theo số vật, để tránh lặp lại lỗi "chỉ chọn ảnh đông" của đợt trước.

### 7.2 Quy tắc chọn điểm yếu (đầu vào của nhánh Targeted và Oracle)

1. Lấy bảng lỗi vượt mức trên dev của model vòng trước.
2. Chỉ xét các nhóm **sửa được bằng thêm ảnh**: lớp yếu, từng lớp riêng, vật nhỏ, bị che, ảnh đông, ảnh thưa (khi báo nhầm tăng), đêm, thời tiết xấu.
3. Chọn **2 nhóm có lỗi vượt mức cao nhất**. Ghi lý do vào nhật ký.
4. Nếu một nhóm đã được nhắm 2 vòng liền mà không cải thiện trên dev, vòng sau chuyển sang nhóm kế tiếp. Trường hợp này ghi rõ "thêm ảnh không giúp", và nó là gợi ý cho cách sửa khác như augmentation.

Dự kiến vòng 1 sẽ là **lớp yếu** và **vật nhỏ**, theo số liệu đợt trước. Nhưng ta để dữ liệu dev của M0 mới quyết định, không đoán trước.

### 7.3 Nhánh Targeted: 500 ảnh gồm 3 phần

```mermaid
flowchart TD
    P["Pool còn lại<br/>(nhãn bị giấu)"] --> S["Model vòng trước chạy trên pool<br/>ảnh gốc + ảnh lật, conf thấp 0,05"]
    S --> T1["Phần 1 · 300 ảnh<br/>nhắm 2 điểm yếu"]
    S --> T2["Phần 2 · 150 ảnh<br/>model không chắc chắn nhất"]
    P --> T3["Phần 3 · 50 ảnh<br/>ngẫu nhiên"]
    T1 & T2 & T3 --> D["Lọc trùng lặp<br/>(đa dạng)"] --> O["500 ảnh"]
```

**Phần 1 · 300 ảnh nhắm điểm yếu (150 ảnh cho mỗi điểm yếu).** Mỗi loại điểm yếu có một "tín hiệu" để đoán ảnh nào chứa nó khi chưa có nhãn:

| Điểm yếu | Tín hiệu chọn ảnh (không cần nhãn) | Giải thích |
|---|---|---|
| Lớp yếu (rider, xe máy, xe đạp) | Tổng conf các hộp lớp yếu mà model dự đoán ở conf 0,05–0,5 | Model "mơ hồ thấy" xe máy, nhiều khả năng ảnh có xe máy mà model chưa chắc. Đây đúng là ảnh cần học |
| Vật nhỏ | Số hộp nhỏ (< 32 px) model dự đoán ở conf thấp, **cộng** số vật model thấy ở 1280 px mà không thấy ở 960 px | Vật chỉ hiện ra khi phóng to là vật nhỏ model đang bỏ sót |
| Bị che / ảnh đông | Số cặp hộp chồng lên nhau (IoU > 0,3) ở conf thấp | Hộp chồng nhau là dấu hiệu vật che nhau |
| Ảnh thưa (khi báo nhầm tăng) | Ảnh model dự đoán ≤ 10 hộp | Dạy model rằng nền trống thì không ra hộp |
| Đêm / thời tiết xấu | Thẻ ảnh | Thẻ có sẵn, rẻ |

Trong mỗi điểm yếu, ta xếp ảnh theo tín hiệu, lấy top 600 (gấp 4 lần số cần), rồi lọc đa dạng còn 150 (mục 7.5).

**Phần 2 · 150 ảnh model không chắc chắn nhất.** Phần này bắt những lỗi chưa nằm trong 2 điểm yếu đã chọn:

- Với mỗi hộp dự đoán: **độ không chắc** = entropy của conf (cao nhất khi conf ≈ 0,5) và **độ không nhất quán** = 1 − IoU với hộp tương ứng ở ảnh lật. Hai số này lấy trung bình.
- Điểm của ảnh = **trung bình 10 hộp điểm cao nhất**. Dùng trung bình thay vì tổng để ảnh đông không tự động thắng.
- Lấy top 600, lọc đa dạng còn 150.

Độ không nhất quán khi lật ảnh bắt được lỗi **hộp lệch**, chiếm 36% lỗi ở đợt trước mà conf không đo được.

**Phần 3 · 50 ảnh ngẫu nhiên.** Giữ cho tập train không bị lệch hẳn về một kiểu ảnh, và để model không quên ảnh "bình thường". Đây là cách xử lý lỗi báo nhầm tăng của M_hard đợt trước.

### 7.4 Nhánh Oracle

Giống hệt Targeted về cấu trúc (300 / 150 / 50), nhưng tín hiệu dùng **nhãn thật**:

- Phần 1: số vật thật thuộc điểm yếu trong ảnh, ví dụ số xe máy thật, số vật nhỏ thật.
- Phần 2: tỉ lệ sót thật của model trên ảnh (không dùng điểm khó FN + 0,5·FP vì nó đo độ đông).

Oracle cho biết: nếu biết trước đáp án thì chọn tốt đến đâu. Khoảng cách Targeted → Oracle là cái giá của việc không có nhãn.

### 7.5 Lọc đa dạng

Chọn top theo điểm dễ lấy nhiều ảnh gần giống nhau, ví dụ cùng một đoạn phố đông. Cách lọc:

1. Lấy vector đặc trưng của mỗi ảnh từ backbone của model (`model.embed()` trong Ultralytics).
2. Chọn tham lam: mỗi lần lấy ảnh **xa nhất** so với các ảnh đã có trong tập train và các ảnh đã chọn (k-center greedy).
3. Giới hạn: không quá 40% số ảnh chọn thuộc cùng một tầng.

### 7.6 Kiểm tra sau mỗi lần chọn

Ghi vào nhật ký (tính bằng nhãn **sau khi** đã mở, chỉ để kiểm tra, không dùng để chọn):

- Trong 500 ảnh vừa chọn có bao nhiêu xe máy, rider, xe đạp, vật nhỏ, so với 500 ảnh của Random. Đây là bằng chứng trực tiếp rằng tín hiệu chọn ảnh hoạt động.
- Số vật trung bình mỗi ảnh. Nếu quá cao so với Random thì cách chọn đang thiên về ảnh đông.
- Tương quan giữa điểm chọn và số hộp. Nếu trên 0,8 thì cảnh báo.

---

## 8. Kế hoạch train trong vòng lặp

### 8.1 Train lại từ đầu hay train tiếp?

| Cách | Ưu | Nhược | Chọn? |
|---|---|---|---|
| Train lại từ COCO mỗi vòng | Sạch, không bị quên | Tốn gấp 3–4 lần | Không (chỉ kiểm tra lại ở cuối nếu dư GPU) |
| **Train tiếp từ checkpoint vòng trước, trên toàn bộ ảnh đã có nhãn** | Rẻ; không quên vì dữ liệu cũ vẫn còn | Có thể kém hơn train mới một chút | **Có** |
| Fine-tune chỉ trên ảnh mới + một ít ảnh cũ | Rẻ nhất | Chính là lỗi quên của đợt trước | Không |

### 8.2 Thiết lập mỗi vòng

| Tham số | Giá trị | Vì sao |
|---|---|---|
| Khởi tạo | Checkpoint tốt nhất của vòng trước (vòng 1: M0) | Train tiếp |
| Dữ liệu train | base + tất cả ảnh đã chọn tới vòng này | Không quên kiến thức cũ |
| Dữ liệu val | dev 1.000 | Chọn checkpoint; không đụng test |
| Optimizer | AdamW (giống M0) | Tránh cú nhảy của đợt trước |
| lr0 | 0,0003, cosine xuống 10% | Nhỏ hơn đỉnh của M0 |
| Warmup | 1 epoch | Tránh sốc ở epoch đầu |
| Epoch | 12 | Đủ để học ảnh mới, vừa thời gian |
| Ảnh | 960 px, batch 16 (giảm 8 nếu thiếu bộ nhớ) | |
| Augmentation | Mặc định Ultralytics; tắt mosaic 3 epoch cuối | Giống M0 |
| Seed | 42 (Random thêm 43) | |

**Điều kiện công bằng:** 3 nhánh dùng **y hệt** thiết lập trên. Chỉ khác 500 ảnh được chọn mỗi vòng.

### 8.3 Dấu hiệu cần dừng và xem lại

- mAP trên dev tụt quá 1 điểm ngay epoch đầu của một vòng: lr vẫn quá cao, giảm còn 0,0001.
- Một nhánh bị lỗi giữa chừng: chạy lại đúng vòng đó từ checkpoint đã lưu, không chạy lại từ đầu.

---

## 9. Đánh giá và ngưỡng thành công

### 9.1 Chỉ số

| Chỉ số | Đo trên | Ghi chú |
|---|---|---|
| mAP50, mAP50-95 | test (tổng thể + từng lát cắt) | Không phụ thuộc ngưỡng conf |
| Recall, số hộp báo nhầm ở conf 0,25 | test, từng lát cắt | Cùng ngưỡng cho mọi model |
| Tỉ lệ sót theo nhóm | test (`hard_case_analysis.py`) | So với đợt trước |
| AUC đường cong theo số ảnh và theo số hộp | test | Tổng hợp cả 3 vòng |
| Khoảng tin cậy 95% (bootstrap) | test | Cho mọi chênh lệch Targeted − Random |

### 9.2 Ngưỡng thành công (đề xuất, chốt ở Bước 0)

Dự án được coi là **thành công** khi đạt cả 3 điều:

1. **Targeted tốt hơn Random trên lát cắt điểm yếu:** sau vòng 3, recall trên lát cắt "lớp yếu" (hoặc điểm yếu chính mà vòng lặp đã nhắm) cao hơn Random **≥ 3 điểm**, khoảng tin cậy không chứa 0.
2. **Không đánh đổi chỗ khác:** mAP50 tổng thể trên test của Targeted **không thấp hơn** Random quá 0,5 điểm, và không lát cắt nào tụt quá 1 điểm so với Random.
3. **Hơn hẳn M0:** model cuối của Targeted có mAP50 tổng thể trên test cao hơn M0 mới (khác đợt trước, khi model fine-tune thấp hơn M0).

**Kết quả phụ cần báo cáo dù đạt hay không:** số ảnh Targeted cần để bằng mAP cuối của Random (tức công gán nhãn tiết kiệm được); khoảng cách Targeted → Oracle; kết quả trên holdout.

Nếu không đạt, báo cáo vẫn có giá trị khi trình bày trung thực, ví dụ "nhắm lớp yếu có tác dụng nhưng vật nhỏ thì thêm ảnh không giúp, cần sửa bằng độ phân giải".

---

## 10. Thời gian và tài nguyên

**Tính theo "ảnh·epoch" (số ảnh × số epoch), để quy đổi khi đã đo được tốc độ thật ở Bước 5:**

| Hạng mục | Ảnh·epoch |
|---|---:|
| M0: 3.000 ảnh × khoảng 40 epoch | 120.000 |
| Một nhánh, 3 vòng × 12 epoch × (3.500 + 4.000 + 4.500) | 144.000 |
| 3 nhánh + 1 seed Random | 576.000 |
| **Tổng train** | **≈ 700.000** |
| Chấm điểm pool: 20.000 ảnh × 2 lần × 3 vòng × 2 nhánh (Random không cần) | ≈ 240.000 lần dự đoán (nhanh hơn train nhiều) |
| Đánh giá: 6.000 ảnh × 4 thời điểm × 4 lần chạy | ≈ 96.000 lần dự đoán |

**Ước tính thô:** khoảng **8–15 giờ GPU T4**, chia thành 5–7 phiên Colab. Con số chính xác sẽ tính lại sau khi đo tốc độ train của M0.

**Nếu thiếu GPU** (theo thứ tự cắt giảm):
1. Bỏ seed thứ hai của Random.
2. Giảm còn 10 epoch mỗi vòng.
3. Chạy vòng lặp ở 640 px, chỉ dùng 960 px cho model cuối.
4. Giảm còn 2 vòng.

**Lưu trữ:** khoảng 2,5 GB dữ liệu trên Drive, cộng checkpoint (mỗi file khoảng 6 MB) và kết quả.

### 10.1 PC với RTX 5050 hay Colab T4?

| | PC RTX 5050 (8 GB) | Colab miễn phí T4 (16 GB) |
|---|---|---|
| Sức tính (FP32) | 13,2 TFLOPS | 8,1 TFLOPS |
| Băng thông bộ nhớ | 320 GB/s | 320 GB/s |
| VRAM | 8 GB: YOLO11n ở 960 px cần batch 8–16 | 16 GB: dư |
| Tốc độ train ước tính | Nhanh hơn T4 khoảng 1,3–1,6 lần (ước tính từ thông số, cần đo) | Mốc so sánh |
| Giới hạn phiên | Không; chạy qua đêm được | Bị ngắt sau vài giờ, có ngày không được cấp GPU |
| Dữ liệu | 80.000 ảnh và nhãn đã ở sẵn trên máy | Phải đưa khoảng 2,5 GB lên Drive, rồi chép vào Colab mỗi phiên |
| Cài đặt | Cần PyTorch ≥ 2.7 bản CUDA 12.8 (card đời Blackwell) | Có sẵn |

**Đề xuất:** train chính trên PC, giữ Colab làm dự phòng. Trước khi chốt, chạy thử: cài PyTorch bản CUDA 12.8, train M0 1 epoch ở 960 px với batch 16 để đo thời gian mỗi epoch và kiểm tra có tràn VRAM không. Tràn thì dùng batch 8.

Lưu ý: PC phải bật suốt lúc train và không dùng GPU cho việc nặng khác.

---

## 11. Rủi ro và cách xử lý

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Random khó thắng trên BDD100K (đã có paper ghi nhận) | Đường cong Targeted và Random chồng nhau | Vẫn là kết quả hợp lệ. Xem tiếp lát cắt điểm yếu, nơi khác biệt rõ hơn |
| Tín hiệu chọn ảnh không chứa điểm yếu | Mục 7.6: 500 ảnh chọn có số xe máy không hơn Random | Đổi tín hiệu (ví dụ dùng độ giống với ảnh mẫu lớp yếu) |
| Chọn lệch về ảnh đông | Tương quan điểm với số hộp > 0,8 | Đã dùng trung bình top-10 và lọc đa dạng; báo cáo thêm theo số hộp |
| Lộ nhãn pool vào nhánh Targeted | Targeted gần bằng Oracle một cách khó tin | Nhãn pool để trong file riêng, chỉ giải nén ảnh đã chọn |
| Bị quên giữa các vòng | mAP dev tụt ở epoch đầu | Giảm lr; đã train trên toàn bộ dữ liệu cũ |
| Colab ngắt giữa chừng | — | Lưu tiến độ sau mỗi vòng; notebook tự chạy tiếp |
| Hết bộ nhớ ở 960 px | Lỗi CUDA OOM | batch 8 |
| Kết quả nhiễu vì chỉ một seed | Chênh lệch nhỏ | Khoảng tin cậy bootstrap + seed thứ hai cho Random |

---

## 12. Danh sách việc cần làm và file sẽ tạo

| # | Việc | File | Trạng thái |
|---|---|---|---|
| 1 | Cấu hình | [`configs/config.yaml`](../configs/config.yaml) | **Xong** |
| 2 | Khảo sát dữ liệu (đọc nhãn từng phần) | [`scripts/bdd_stream.py`](../scripts/bdd_stream.py), `step1_profile.py` | **Xong** |
| 3 | Chia tập theo tầng + lát cắt | [`scripts/step2_split.py`](../scripts/step2_split.py) | **Xong** |
| 4 | Chuyển nhãn + đóng gói, giấu nhãn pool | `prepare_data.py` (sửa) | Chưa làm |
| 5 | Chấm điểm và chọn ảnh 3 nhánh | [`scripts/al_round.py`](../scripts/al_round.py) | Chưa làm |
| 6 | Đánh giá theo lát cắt + bootstrap | [`scripts/eval_slices.py`](../scripts/eval_slices.py) | Chưa làm |
| 7 | Notebook chạy toàn bộ vòng lặp, tự chạy tiếp khi ngắt | notebook vòng lặp (thay bằng [`scripts/al_round.py`](../scripts/al_round.py)) | Chưa làm |
| 8 | Nhật ký vòng lặp (tự sinh) | `NHAT_KY_VONG_LAP.md` | Chưa làm |
| 9 | Hướng dẫn chạy | hướng dẫn chạy (nay ở `README.md`) | Chưa làm |
| 10 | Báo cáo | [`docs/BAO_CAO.md`](BAO_CAO.md) | Sau khi có kết quả |

**Thứ tự làm khi nhóm chốt:** 1 → 2–3 (chạy trên máy, xem kết quả khảo sát cùng nhóm) → 4 → 5–7 (kiểm tra trên dữ liệu nhỏ trước) → chạy trên Colab.

---

## 13. Những điểm còn mở

1. **Ngưỡng thành công** ở mục 9.2: nhóm có muốn đổi con số không?
2. **Mentor** muốn nói đúng "image augmentation" và "domain adaptation" không? Có muốn làm Bước 9 không?
3. **Chạy ở đâu:** nhóm có PC với RTX 5050 8 GB. Đề xuất: train chính trên PC (nhanh hơn T4, không giới hạn phiên, dữ liệu đã ở sẵn trên máy), Colab làm dự phòng. Cần chạy thử 1 epoch trên PC trước khi chốt (xem mục 10.1).
4. **Tỉ lệ 300 / 150 / 50** trong nhánh Targeted: giữ nguyên hay đổi?
