# M35 · Kế hoạch đợt cuối: Hard example theo loại lỗi, so sánh M2 (ôn ảnh cũ) với M1 (chỉ ảnh mới)

> **Ghi chú:** đây là kế hoạch đợt cuối **đã được nhóm duyệt trước khi chạy chính thức**. Mục 1–13 là kế hoạch, mục 14 ghi lại trạng thái thực hiện và kết quả thật. Số liệu đầy đủ xem [báo cáo chi tiết đợt cuối](bao-cao/BAO_CAO_DOT_CUOI.md).

**Phiên bản:** 2.0 · **Ngày lập:** 12/12/2026 · **Cập nhật sau chạy thử:** 13/12/2026\
**Dựa trên:** kết quả hai đợt trước ([báo cáo](../archive/dot-truoc/docs/BAO_CAO.md), [kế hoạch đợt trước](../archive/dot-truoc/docs/KE_HOACH.md)), [sổ quyết định](SO_QUYET_DINH.md) QĐ-001 đến QĐ-008\
**Cấu hình chạy:** [`configs/config.yaml`](../configs/config.yaml)

---

## Mục lục

1. [Tóm tắt một trang](#1-tóm-tắt-một-trang)
2. [Các đợt trước dạy ta điều gì](#2-các-đợt-trước-dạy-ta-điều-gì)
3. [Hard example là gì](#3-hard-example-là-gì)
4. [Khái niệm dùng trong kế hoạch](#4-khái-niệm-dùng-trong-kế-hoạch)
5. [Dữ liệu và các tập](#5-dữ-liệu-và-các-tập)
6. [Toàn cảnh quy trình](#6-toàn-cảnh-quy-trình)
7. [Các bước triển khai chi tiết](#7-các-bước-triển-khai-chi-tiết)
8. [Cách chọn ảnh mỗi vòng](#8-cách-chọn-ảnh-mỗi-vòng)
9. [Kế hoạch train](#9-kế-hoạch-train)
10. [Đánh giá và ngưỡng thành công](#10-đánh-giá-và-ngưỡng-thành-công)
11. [Thời gian và tài nguyên](#11-thời-gian-và-tài-nguyên)
12. [Rủi ro và cách xử lý](#12-rủi-ro-và-cách-xử-lý)
13. [Danh sách việc và file đầu ra](#13-danh-sách-việc-và-file-đầu-ra)
14. [Trạng thái thực hiện](#14-trạng-thái-thực-hiện)

---

## 1. Tóm tắt một trang

**Câu hỏi của đợt cuối:**

> Khi fine-tune model để sửa điểm yếu, nên học **chỉ ảnh khó mới** hay **ôn lại ảnh cũ cùng với ảnh khó mới**? Và vòng lặp "tìm điểm yếu → chọn ảnh → học lại" có sửa đúng chỗ yếu không?

**Ba câu hỏi cụ thể cần trả lời:**

1. **Ôn ảnh cũ có cần không?** Với cùng cách chọn ảnh, M2 (60% ảnh cũ + 40% ảnh khó mới) có tốt hơn M1 (chỉ ảnh khó mới) không?
2. **Vòng lặp có sửa đúng chỗ không?** Ảnh chọn ra có chứa đúng loại lỗi đang nhắm không, và lỗi đó có giảm không?
3. **Có hơn model gốc không?** M2 cuối có tốt hơn M0 trên một tập chưa từng dùng để quyết định không?

**Năm thay đổi so với đợt trước:**

| # | Đợt trước | Đợt cuối |
|---|---|---|
| 1 | Các tập base / dev / pool / test / holdout | Chia lại theo tỉ lệ **train:test:val = 7:3:1** cộng **pool 10**, vẫn 27 tầng |
| 2 | "Điểm yếu" là một nhóm lớp | Điểm yếu là một cặp **loại lỗi × nhóm lớp**, với **8 loại lỗi** có định nghĩa đo được |
| 3 | Ba nhánh Random / Targeted / Oracle | **Bỏ Random và Oracle** (đã trả lời xong). So sánh **M2** với **M1** |
| 4 | Fine-tune trên toàn bộ dữ liệu đã có | M2 trộn **60% ảnh cũ + 40% ảnh mới**, M1 **chỉ ảnh mới** |
| 5 | Chạy thẳng một lần | **Chạy thử quy mô nhỏ** trên PC trước, sửa công thức, rồi mới **chạy chính thức** trên GPU thuê |

**Hai nhánh so sánh** (cùng công thức chọn ảnh, cùng cách train, chỉ khác dữ liệu fine-tune):

| Nhánh | Tập fine-tune mỗi vòng | Chọn điểm yếu | Vai trò |
|---|---|---|---|
| **M2** | 1.000 ảnh mới + 1.500 ảnh cũ (40% / 60%) | Nhóm chốt theo phiếu phân tích và quy tắc viết sẵn | Phương pháp đề xuất |
| **M1** | Chỉ 1.000 ảnh mới | Tự động lấy 2 điểm yếu ưu tiên cao nhất | Cách fine-tune cơ bản |

**Kết quả cần có cuối đợt:** bảng M0 / M1 / M2 qua 3 vòng trên val niêm phong và toàn bộ val, kèm khoảng tin cậy; bảng 8 loại lỗi của từng model; hệ số trúng của ảnh chọn ở mỗi vòng; lý do chốt điểm yếu từng vòng; đối chiếu 4 ngưỡng thành công.

---

## 2. Các đợt trước dạy ta điều gì

| Phát hiện | Con số | Hệ quả cho đợt cuối |
|---|---|---|
| Fine-tune một lần chỉ trên ca khó làm model kém đi | mAP50 32,6 → 31,6 | So sánh trực tiếp "chỉ học ca khó" (M1) với "ôn cũ + học mới" (M2) |
| Chia theo 27 tầng giữ được tỉ lệ kho | Các tập khớp kho tới khoảng 0,1 điểm % | Giữ nguyên cách chia và công thức n_s = N × K_s / K ([QĐ-002](SO_QUYET_DINH.md#qđ-002)) |
| Chọn ảnh theo điểm yếu, không nhìn nhãn, tốt hơn ngẫu nhiên | mAP50 47,0 so với 45,2 trên test | Giữ công thức 60/30/10 ([QĐ-005](SO_QUYET_DINH.md#qđ-005)). Bỏ nhánh Random và Oracle |
| "Điểm yếu" chỉ là nhóm lớp, chưa nói model sai **kiểu gì** | | Phân lỗi thành 8 loại L1–L8 ([QĐ-006](SO_QUYET_DINH.md#qđ-006)) |
| Vật < 16 px bị sót vì độ phân giải, thêm ảnh không giúp | | Đánh dấu L3, L4 là "khó sửa bằng thêm ảnh" khi xếp ưu tiên |
| Dùng cùng một tập để chọn và chấm làm điểm bị thổi phồng | | Tách tập ra quyết định (test) khỏi tập chấm cuối (val niêm phong) ([QĐ-003](SO_QUYET_DINH.md#qđ-003)) |

---

## 3. Hard example là gì

**Định nghĩa chung.** Hard example (mẫu khó) là dữ liệu mà **model hiện tại** xử lý sai hoặc không chắc chắn. "Khó" luôn tương đối với một model cụ thể: ảnh khó với M0 có thể đã dễ với model vòng sau, nên mỗi vòng phải đo lại.

**Định nghĩa trong dự án, ở hai cấp:**

| Cấp | Hard example là | Đo bằng |
|---|---|---|
| **Vật** | Một vật thật bị model **sót** (L1–L7), hoặc một hộp model **báo nhầm** (L8), ở ngưỡng tin cậy 0,25 và IoU 0,5 | Ghép dự đoán với nhãn trên tập test, phân vào 8 loại lỗi ([mục 7, Bước 2](#bước-2--train-m0-và-phân-loại-lỗi)) |
| **Ảnh** | Một ảnh trong pool **chưa gán nhãn**, được dự đoán là chứa nhiều hard example **thuộc điểm yếu đang nhắm**, hoặc là ảnh model **không chắc chắn** | Điểm chọn ảnh tính **không cần nhãn** từ dự đoán của model ([mục 8](#8-cách-chọn-ảnh-mỗi-vòng)) |

Ba nguyên tắc đi kèm:

1. **Không dùng nhãn khi chọn.** Độ khó của ảnh pool được ước lượng từ dự đoán của model. Sau khi mở nhãn, **hệ số trúng** kiểm tra lại ước lượng đó.
2. **Khó phải đúng loại.** Ảnh nhiều lỗi chưa chắc có ích: ảnh toàn đèn giao thông < 16 px rất khó nhưng thêm vào hầu như không sửa được. Vì vậy ảnh khó được gắn với **điểm yếu có ưu tiên cao**, tức loại lỗi sửa được bằng thêm dữ liệu.
3. **Không chỉ toàn ảnh khó.** Mỗi vòng 60% ảnh theo điểm yếu, 30% theo độ bất định, 10% ngẫu nhiên. M2 trộn thêm 60% ảnh cũ khi fine-tune để model không lệch hẳn về ca khó.

---

## 4. Khái niệm dùng trong kế hoạch

| Thuật ngữ | Nghĩa |
|---|---|
| **Pool** | Kho ảnh "chưa có nhãn". Nhãn BDD có sẵn nhưng bị **giấu**, chỉ "mở" khi ảnh được chọn, coi như vừa thuê người gán |
| **test** | "Bài kiểm tra thử": chọn checkpoint, phân loại lỗi, xếp ưu tiên điểm yếu mỗi vòng |
| **val** | "Đề thi thật": niêm phong, chỉ dùng chấm cuối. Không quyết định nào dùng tới val |
| **val đầy đủ** | Toàn bộ 10.000 ảnh val BDD100K, bảng phụ khi chấm cuối |
| **Tầng** | Nhóm ảnh cùng kiểu: thời điểm × thời tiết × mật độ, tổng 27 tầng |
| **Loại lỗi** | Một trong 8 loại L1–L8, mỗi lỗi được gán đúng một loại |
| **Điểm yếu** | Một cặp loại lỗi × nhóm lớp, ví dụ "L1 nhận nhầm lớp × xe lớn" |
| **Nhóm lớp** | pedestrian · lớp yếu (rider, xe máy, xe đạp) · car · xe lớn (truck, bus) · traffic light · traffic sign |
| **Lỗi vượt** | Số lỗi của điểm yếu trừ đi mức bình thường (số vật của nhóm × tỉ lệ lỗi chung) |
| **Hệ số trúng** | (số lỗi đúng điểm yếu trên mỗi ảnh đã chọn) ÷ (số lỗi đó trên mỗi ảnh của test). Bằng 1 là không hơn chọn bừa, **≥ 1,5 là trúng** |
| **Phiếu phân tích** | Bản tổng hợp trước mỗi vòng: xếp hạng điểm yếu, lỗi đã nhắm có giảm không, hệ số trúng, tác dụng phụ, đề xuất chốt |
| **Chạy thử quy mô nhỏ** | Toàn bộ quy trình trên tập thu nhỏ 1/10, chạy trên PC, để phát hiện vấn đề |
| **Chạy chính thức** | Toàn bộ quy trình ở cỡ đầy đủ, chạy trên GPU thuê, dùng để kết luận |

---

## 5. Dữ liệu và các tập

Kho BDD100K có nhãn: **69.863 ảnh train** và **10.000 ảnh val** ([QĐ-001](SO_QUYET_DINH.md#qđ-001)). Dữ liệu không nằm trong repo.

| Tập | Lấy từ | Tỉ lệ | Chạy thử quy mô nhỏ | **Chạy chính thức** | Dùng để |
|---|---|---:|---:|---:|---|
| **train** | train BDD | 7 | 700 | **7.000** | Train M0. Là "ảnh cũ" M2 ôn lại mỗi vòng |
| **test** | train BDD | 3 | 300 | **3.000** | Chọn checkpoint, phân loại lỗi, xếp ưu tiên |
| **val** | val BDD | 1 | 100 | **1.000** | Chấm cuối, niêm phong |
| **pool** | train BDD | 10 | 1.000 | **10.000** | Kho chọn ảnh khó, nhãn bị giấu |
| val đầy đủ | val BDD | | | 10.000 | Bảng phụ khi chấm cuối |

Nhóm chốt các điểm sau trước khi chia:

- **Pool lấy từ train BDD**, vì val BDD chỉ có 10.000 ảnh và đã dùng để chấm cuối.
- **Chia cỡ chính thức trước**, rồi bốc tập quy mô nhỏ theo tầng **từ bên trong** các tập chính thức. Hai lần chạy dùng chung một bộ ảnh, kết quả chạy thử là một mẫu nhỏ của chạy chính thức.
- **test làm bài kiểm tra thử, val làm đề thi thật** ([QĐ-003](SO_QUYET_DINH.md#qđ-003)). test lớn gấp 3 lần val nên thống kê lỗi mỗi vòng ổn định hơn; val lấy từ nguồn khác nên điểm cuối khách quan hơn.
- **Chấm thêm trên toàn bộ val 10.000 ảnh**, vì val 1.000 ảnh chỉ có khoảng 50 xe máy, khoảng tin cậy lớp yếu sẽ rộng. Việc này không tốn công gán nhãn.

---

## 6. Toàn cảnh quy trình

```mermaid
flowchart TD
    S1["Bước 1 · Chia tập theo 27 tầng<br/>train 7.000 · test 3.000 · val 1.000 · pool 10.000"] --> S2["Bước 2 · Train M0<br/>phân 8 loại lỗi, xếp ưu tiên"]
    S2 --> S3["Bước 3 · Chạy thử quy mô nhỏ<br/>trên PC, sửa công thức"]
    S3 --> S4
    subgraph S4["Bước 4 · Vòng lặp chính thức (3 vòng × 2 nhánh)"]
        direction LR
        A["Phiếu phân tích<br/>trên test"] --> B["Chốt 2 điểm yếu<br/>loại lỗi × nhóm lớp"] --> C["Chọn 1.000 ảnh<br/>từ pool, không nhìn nhãn"] --> D["Mở nhãn<br/>đo hệ số trúng"] --> E["Fine-tune<br/>M2: 60% cũ + 40% mới<br/>M1: chỉ ảnh mới"] --> A
    end
    S4 --> S5["Bước 5 · Chấm cuối<br/>val 1.000 + val đầy đủ 10.000"]
```

| Bước | Việc làm | Đầu ra | Bước sau dùng để |
|---|---|---|---|
| 1 | Chia tập theo 27 tầng | 4 tập + val đầy đủ | Train M0, tìm lỗi, chọn ảnh, chấm cuối |
| 2 | Train M0, phân 8 loại lỗi, xếp ưu tiên | M0, bảng lỗi, bảng điểm yếu | Điểm xuất phát chung của M1 và M2 |
| 3 | Chạy thử toàn bộ quy trình ở quy mô nhỏ | Danh sách chỉnh sửa | Chốt công thức trước khi thuê GPU |
| 4 | Vòng lặp 3 vòng cho M2 và M1 | 6 model, phiếu phân tích, lý do chốt | Chấm cuối |
| 5 | Chấm cuối trên val niêm phong và val đầy đủ | Bảng so sánh, khoảng tin cậy, ngưỡng | Trả lời 3 câu hỏi ở mục 1 |

---

## 7. Các bước triển khai chi tiết

### Bước 1 · Chia tập theo tầng

- **Tầng** = thời điểm (ngày / đêm / bình minh-hoàng hôn) × thời tiết (tốt / xấu / không rõ) × mật độ (thưa ≤ 10 vật, vừa 11–25, đông > 25) = **27 tầng**. Dùng lại kết quả khảo sát kho `profile.csv` của đợt trước.
- **Số ảnh mỗi tầng:** n_s = N × K_s / K. Làm tròn xuống, phần thiếu dồn cho tầng có phần lẻ lớn nhất.
- Trong mỗi tầng bốc ngẫu nhiên (seed 42), lần lượt train → test → pool. Không ảnh nào thuộc hai tập.
- Chuyển nhãn sang định dạng YOLO, giữ 10 lớp detection. Mọi đường dẫn trong file danh sách là **đường dẫn tương đối**, để cùng một bộ file chạy được trên PC, trong Docker và trên GPU thuê.

**Kiểm tra sau bước:** tỉ lệ ảnh đêm, thời tiết xấu, ảnh đông, ảnh thưa của mọi tập khớp kho; không ảnh nào trùng giữa các tập.

### Bước 2 · Train M0 và phân loại lỗi

**Train M0:** YOLO11n khởi tạo từ COCO, ảnh 960 px, batch 16, AdamW, lr0 0,001, warmup 3, cosine, **đủ 60 epoch** ([QĐ-004](SO_QUYET_DINH.md#qđ-004)), chọn checkpoint tốt nhất trên test.

**Phân loại lỗi:** chạy M0 trên test, ghép mỗi hộp dự đoán (tin cậy ≥ 0,25) với vật thật. Mỗi vật bị sót và mỗi hộp báo sai được gán **đúng một** loại, kiểm tra theo thứ tự trong bảng, nên tổng các loại bằng đúng tổng số lỗi.

| Mã | Loại lỗi | Định nghĩa đo được | Sửa được bằng thêm ảnh |
|---|---|---|:---:|
| **L1** | Nhận nhầm lớp | Vật bị sót, có hộp **khác lớp** trùng vật với IoU ≥ 0,5 | 3 |
| **L2** | Hộp lệch | Có hộp **đúng lớp** nhưng IoU chỉ 0,1–0,5 | 2 |
| **L3** | Sót vì rất nhỏ | Vật < 16 px (căn bậc hai diện tích hộp) | 1 |
| **L4** | Sót vì nhỏ | Vật 16–32 px | 1 |
| **L5** | Sót vì bị che / cắt mép | Vật ≥ 32 px, nhãn ghi bị che hoặc bị cắt mép | 2 |
| **L6** | Sót vì điều kiện khó | Vật ≥ 32 px, không bị che, ảnh đêm hoặc thời tiết xấu | 2 |
| **L7** | Sót vật rõ (thiếu dữ liệu) | Vật ≥ 32 px, không bị che, ban ngày trời tốt mà vẫn sót | 3 |
| **L8** | Báo vật không có | Hộp không trùng vật nào (IoU < 0,1) hoặc là hộp trùng lặp | 1 |

**Xếp ưu tiên điểm yếu:**

> **Ưu tiên = Ảnh hưởng × Sửa được × An toàn**

| Thành phần | Cách tính |
|---|---|
| **Ảnh hưởng** | % lỗi vượt của điểm yếu trên tổng lỗi vượt |
| **Sửa được** (1–3) | Theo loại lỗi, cột cuối của bảng trên |
| **An toàn** (1–3) | 3: pedestrian, lớp yếu · 2: car, xe lớn · 1: traffic light, traffic sign |

Điểm yếu bị loại (ưu tiên = 0) nếu: ít hơn 30 lỗi trên test; không vượt mức chung; hoặc pool có ít hơn 2 × 300 ảnh chứa nhóm lớp đó (ước tính từ dự đoán, không nhìn nhãn).

**Đầu ra:** bảng 8 loại lỗi theo nhóm lớp, bảng xếp hạng điểm yếu, ảnh minh hoạ mỗi loại lỗi.

### Bước 3 · Chạy thử quy mô nhỏ

**Mục đích:** trả lời hai câu hỏi trước khi tốn tiền GPU: quy trình có chạy trọn vẹn trên dữ liệu thật không, và công thức chọn điểm yếu, chọn ảnh có làm đúng ý đồ không.

| | Chạy thử quy mô nhỏ |
|---|---|
| Dữ liệu | train 700 · test 300 · val 100 · pool 1.000, bốc từ bên trong các tập chính thức |
| Mỗi vòng | 100 ảnh mới (60 / 30 / 10). M2 = 100 mới + 150 cũ; M1 = 100 mới |
| Máy | PC của nhóm, RTX 5050 8 GB, Docker + Jupyter |

Số liệu ở quy mô nhỏ **chỉ dùng để phát hiện vấn đề**, không dùng để kết luận M1 hay M2 tốt hơn (val chỉ 100 ảnh).

**Sáu chỉnh sửa nhóm chốt sau lần chạy thử đầu** ([QĐ-007](SO_QUYET_DINH.md#qđ-007)):

| # | Vấn đề thấy ở lần chạy thử đầu | Chỉnh sửa |
|---|---|---|
| 1 | Quy tắc tự động chọn lại "L1 × xe lớn" ở cả 6 lượt dù lỗi gần như đứng yên | Mỗi vòng có **phiếu phân tích**, đọc xong mới chốt điểm yếu |
| 2 | "L2 × car" thực chất chọn ảnh nhiều xe, không phải ảnh có hộp xe lệch | **Điểm ảnh riêng cho từng loại lỗi** (mục 8) |
| 3 | Không biết ảnh chọn có trúng không | **Đo hệ số trúng** sau khi mở nhãn |
| 4 | Cả hai nhánh tụt khoảng 2,5 điểm dưới M0 ngay vòng 1, báo nhầm tăng vọt | **Fine-tune nhẹ tay hơn:** lr0 0,0003 → 0,0001, warmup 1 → 2, khoá 10 lớp đầu, áp dụng cho cả M1 và M2 |
| 5 | "Ảnh hưởng" chia ba theo thứ hạng nên quá thô | Ảnh hưởng là **số liên tục** (% lỗi vượt), tối thiểu 30 lỗi, "đủ ảnh" thành điều kiện loại |
| 6 | Ngưỡng 2 và 4 cố định là lớp yếu, trong khi điểm yếu được nhắm là xe lớn | Ngưỡng 2 và 4 đo trên **nhóm lớp được nhắm nhiều lượt nhất** |

Sau khi sửa, chạy lại quy mô nhỏ để xác nhận rồi mới sang Bước 4.

### Bước 4 · Vòng lặp chính thức

Mỗi vòng, với mỗi nhánh, theo thứ tự:

1. **Phiếu phân tích:** đo model hiện tại của nhánh trên test, phân 8 loại lỗi, xếp hạng điểm yếu, so lỗi đã nhắm với vòng trước, tính hệ số trúng của vòng trước, xem nhóm lớp nào đang tụt recall so với M0.
2. **Chốt 2 điểm yếu:** M2 theo quy tắc ở dưới, ghi lý do vào file riêng. M1 tự động lấy 2 điểm yếu ưu tiên cao nhất.
3. **Chọn 1.000 ảnh** từ phần pool còn lại, không nhìn nhãn (mục 8).
4. **Mở nhãn** 1.000 ảnh đó và đo hệ số trúng.
5. **Fine-tune** từ model vòng trước của chính nhánh đó (mục 9).

**Quy tắc nhóm chốt điểm yếu cho M2** (viết sẵn từ bài học chạy thử, áp dụng như nhau ở cả 3 vòng):

1. Chỉ xét điểm yếu có ưu tiên > 0 theo điều kiện loại ở Bước 2.
2. **Loại** điểm yếu đã nhắm từ 2 vòng trở lên mà lỗi chưa giảm ít nhất 5% so với lúc bắt đầu nhắm.
3. **Loại** điểm yếu vừa nhắm ở vòng trước mà hệ số trúng < 1,5 và lỗi không giảm.
4. Nhóm lớp đang **tụt recall ≥ 1 điểm** so với M0 (trên test) được nhân ưu tiên × 1,5, để sửa tác dụng phụ.
5. Chọn 2 điểm yếu ưu tiên cao nhất, thuộc **2 nhóm lớp khác nhau**, **tối đa 1 điểm yếu vật nhỏ** (L3 hoặc L4). Thiếu ứng viên thì nới dần: giới hạn vật nhỏ → khác nhóm → lấy điểm yếu bị loại có lỗi vượt lớn nhất.

Cố định quy tắc trước giúp cách chốt **lặp lại được**, không phụ thuộc cảm tính từng vòng. Nếu muốn đổi lựa chọn, có thể dừng giữa hai vòng và chốt tay, mọi lý do vẫn được ghi lại.

**M1 tự chạy vòng lặp riêng**, dùng model của chính nó để tìm lỗi và chọn ảnh, thay vì dùng lại ảnh M2 đã chọn. Đây là cách một người làm thực tế sẽ dùng, nên phép so là "phương pháp với phương pháp" ([QĐ-008](SO_QUYET_DINH.md#qđ-008)).

### Bước 5 · Chấm cuối

Chấm **M0, M1 và M2 ở cả 3 vòng** cùng một cách trên val 1.000 ảnh niêm phong và val đầy đủ 10.000 ảnh (chi tiết ở mục 10). Đối chiếu 4 ngưỡng thành công trên val 1.000 ảnh, đúng như đã chốt.

---

## 8. Cách chọn ảnh mỗi vòng

### 8.1 Thành phần 1.000 ảnh

| Phần | Số ảnh | Điểm của ảnh (không nhìn nhãn) |
|---|---:|---|
| Điểm yếu 1 | 300 | Theo loại lỗi của điểm yếu (bảng 8.2) |
| Điểm yếu 2 | 300 | Theo loại lỗi của điểm yếu |
| Bất định | 300 | Trung bình top-10 hộp của ½ × [entropy lớp + (1 − IoU giữa ảnh gốc và ảnh lật)] |
| Ngẫu nhiên | 100 | Bốc ngẫu nhiên |

Tỉ lệ 60 / 30 / 10 giữ nguyên từ đợt trước. Mỗi vòng lấy 10% pool, nên sau 3 vòng còn 70% pool để chọn.

### 8.2 Điểm ảnh theo loại lỗi

| Loại lỗi của điểm yếu | Điểm của ảnh |
|---|---|
| L1 nhận nhầm lớp | Tổng min(tin cậy) của các cặp hộp **khác lớp** chồng nhau (IoU ≥ 0,6), có một hộp thuộc nhóm. Model đặt hai nhãn lên cùng một vật nghĩa là đang phân vân |
| L5 bị che | Tổng tin cậy hộp của nhóm bị hộp khác chồng lên (IoU ≥ 0,3) |
| L6 điều kiện khó | Tổng tin cậy hộp của nhóm, chỉ tính ảnh đêm hoặc trời xấu |
| L2, L3, L4, L7 | Tổng tin cậy hộp của nhóm (tin cậy ≥ 0,05) |

L2 dùng tổng tin cậy thay cho cách so ảnh lật, vì ở lần chạy thử cách so ảnh lật chỉ trúng 0,7 lần, kém cả chọn bừa.

### 8.3 Lọc đa dạng

Mỗi phần lấy dư **4 lần** số ảnh cần làm ứng viên, rồi lọc bằng **k-center** trên đặc trưng ảnh, mỗi tầng **không quá 40%** số ảnh của phần đó. Mục đích: không dồn vào một kiểu ảnh.

### 8.4 Kiểm tra sau mỗi lần chọn

Sau khi mở nhãn, đếm cho từng phần: số vật, vật lớp yếu, truck + bus, pedestrian, ảnh đêm, ảnh đông, và **hệ số trúng** của từng điểm yếu. Phần điểm yếu phải đạt **≥ 1,5**; phần bất định và ngẫu nhiên kỳ vọng quanh 1.

---

## 9. Kế hoạch train

| | M0 | Fine-tune mỗi vòng (M1 và M2) |
|---|---|---|
| Khởi tạo | YOLO11n, trọng số COCO | Model vòng trước của chính nhánh |
| Ảnh, batch, optimizer | 960 px, 16, AdamW | Giống M0 |
| Epoch | 60 | 12 |
| lr0, warmup | 0,001, 3 epoch | 0,0001, 2 epoch |
| Lịch lr | cosine | cosine, lrf 0,1 |
| Khác | | Khoá 10 lớp đầu (backbone), tắt mosaic 3 epoch cuối |
| Chọn checkpoint | Tốt nhất trên test | Tốt nhất trên test |

**Dữ liệu fine-tune mỗi vòng:**

- **M2:** 1.000 ảnh mới của vòng + 1.500 ảnh cũ. Ảnh cũ bốc lại mỗi vòng theo tầng, từ train và ảnh đã chọn ở các vòng trước, để model ôn được nhiều ảnh cũ khác nhau.
- **M1:** chỉ 1.000 ảnh mới của vòng.

Tỉ lệ 60 / 40 được hiểu là tỉ lệ **trong tập fine-tune của từng vòng**. Cách hiểu "60 / 40 trên toàn bộ dữ liệu có nhãn" không khả thi: với train 7.000 ảnh, ảnh mới phải lên tới khoảng 4.667.

**Dấu hiệu cần dừng và xem lại:** mAP50 trên test tụt dưới M0 sau vòng 1; báo nhầm (L8) tăng liên tục qua các vòng; checkpoint tốt nhất luôn rơi vào 1–2 epoch đầu.

---

## 10. Đánh giá và ngưỡng thành công

### 10.1 Chỉ số

- mAP50 tổng trên **9 lớp** (bỏ lớp train vì quá hiếm), IoU 0,5.
- Precision và recall ở ngưỡng tin cậy 0,25.
- AP và recall theo lớp, theo nhóm lớp, theo vật nhỏ < 32 px, theo ảnh đêm.
- Bảng 8 loại lỗi của từng model.
- Khoảng tin cậy 95% bằng **bootstrap ghép cặp 1.000 lần** trên ảnh. Chênh lệch có ý nghĩa khi khoảng tin cậy không chứa 0, đánh dấu `*`.

### 10.2 Ngưỡng thành công (chốt trước khi chạy chính thức, đo trên val 1.000 ảnh)

| # | Ngưỡng | Ý nghĩa |
|---|---|---|
| 1 | M2 cuối > M0 về mAP50 tổng, khoảng tin cậy 95% không chứa 0 | Vòng lặp có ích |
| 2 | Nhóm lớp được M2 nhắm nhiều lượt nhất: recall M2 − M0 ≥ +3 điểm | Sửa đúng chỗ |
| 3 | M2 cuối hơn M1 cuối về mAP50 tổng | Ôn ảnh cũ chống quên |
| 4 | Ở nhóm lớp đó, recall M2 không kém M1 quá 1 điểm | Ôn ảnh cũ không làm mất phần sửa lỗi |

Ngưỡng 3 và 4 cùng đạt nghĩa là M2 vừa sửa được lỗi vừa không quên.

---

## 11. Thời gian và tài nguyên

| Việc | Máy | Ước tính khi lập kế hoạch |
|---|---|---|
| Chạy thử quy mô nhỏ (toàn bộ quy trình) | PC của nhóm, RTX 5050 8 GB, Docker + Jupyter | 45–60 phút |
| Chạy chính thức: M0, 3 vòng × 2 nhánh, chấm cuối | GPU thuê RTX 4090 24 GB | 2,5–4 giờ |

**Môi trường:**

- Docker image PyTorch có CUDA 12.8 (RTX 5050 là dòng Blackwell), `ultralytics==8.4.235`, JupyterLab ([`docker/`](../docker/)).
- Chạy chính thức bằng một lệnh, chạy nền, bị ngắt thì chạy lại đúng lệnh đó: xem [HUONG_DAN_RUNPOD.md](HUONG_DAN_RUNPOD.md).
- Chỉ mang lên GPU thuê đúng các ảnh cần dùng (khoảng 21.000 ảnh), không mang cả BDD100K.

---

## 12. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Fine-tune làm model "sốc", tụt dưới M0 ở vòng 1 | Đã thấy ở lần chạy thử đầu. Dùng lr nhỏ, warmup 2, khoá backbone cho cả hai nhánh |
| Ảnh chọn không đúng loại lỗi | Điểm ảnh riêng theo loại lỗi; đo hệ số trúng mỗi vòng |
| Chọn lại mãi một điểm yếu không giảm | Quy tắc 2 và 3 tự loại điểm yếu đó |
| Pool không đủ ảnh cho lớp yếu | Điều kiện loại "pool < 2 × 300 ảnh"; ghi lại là hạn chế |
| val 1.000 ảnh quá ít vật lớp hiếm | Chấm thêm trên val đầy đủ 10.000 ảnh |
| Phiên GPU thuê bị ngắt giữa chừng | Mỗi bước lưu kết quả ra đĩa. Chạy lại lệnh: M0 tiếp từ `last.pt`, vòng đang dở train lại từ đầu vòng, giữ nguyên ảnh đã chọn |
| Hết RAM khi đọc ảnh | Giảm số worker (8 → 4) |
| Khoá 10 lớp có thể quá bảo thủ với 2.500 ảnh fine-tune | Giữ nguyên để so được với lần chạy thử; nếu M2 không lên, đây là thứ thử đầu tiên ở đợt sau |
| Mỗi nhánh chỉ train một lần (một seed) | Báo cáo khoảng tin cậy bootstrap; ghi là hạn chế |

---

## 13. Danh sách việc và file đầu ra

| # | Việc | Code | Đầu ra |
|---|---|---|---|
| 1 | Dựng Docker, kiểm tra GPU trên PC | `docker/` | Môi trường chạy thử |
| 2 | Chia tập, chuyển nhãn YOLO | `src/split.py`, `src/prepare.py` | Danh sách ảnh từng tập, `SPLIT.md` |
| 3 | Train M0, phân loại lỗi, xếp ưu tiên | `src/cli.py m0`, `src/errors.py` | M0, bảng lỗi `loi_*.md/json` |
| 4 | Chạy thử quy mô nhỏ, sửa công thức | `notebooks/chay_thu.ipynb` | Danh sách 6 chỉnh sửa |
| 5 | Đóng gói dữ liệu cho GPU thuê | `src/pack.py` | Gói dữ liệu và notebook |
| 6 | Vòng lặp chính thức 3 vòng × 2 nhánh | `src/loop.py`, `src/cli.py tat-ca` | 6 model, `PHAN_TICH_VONG_1–3.md`, `LY_DO_CHOT_VONG_1–3.md`, `NHAT_KY.md` |
| 7 | Chấm cuối trên val và val đầy đủ | `src/evaluate.py`, `src/report.py` | `KET_QUA.md`, `cham_val_cuoi.md`, `cham_val_full_cuoi.md` |
| 8 | Viết báo cáo | `tools/build_pdf.py` | Báo cáo chi tiết, báo cáo tóm tắt, trang web demo |

Sơ đồ module và luồng dữ liệu xem [KIEN_TRUC.md](KIEN_TRUC.md); đặc tả từng hàm xem [DAC_TA_THIET_KE.md](DAC_TA_THIET_KE.md); kiểm thử xem [KIEM_THU.md](KIEM_THU.md).

---

## 14. Trạng thái thực hiện

**Cập nhật 13/12/2026: đã hoàn thành cả 5 bước.** Báo cáo: [chi tiết](bao-cao/BAO_CAO_DOT_CUOI.md) · [tóm tắt](bao-cao/BAO_CAO_TOM_TAT.md).

| Bước | Trạng thái | Kết quả chính |
|---|---|---|
| 1 · Chia tập | Xong | Tỉ lệ ảnh đêm, thời tiết xấu, ảnh đông, ảnh thưa của mọi tập khớp kho tới 0,1 điểm % |
| 2 · M0 và phân loại lỗi | Xong | M0 train đủ 60 epoch, checkpoint tốt nhất ở epoch 42 (chọn trên test); mAP50 val 50,0, val đầy đủ 48,8. Báo nhầm L8 chiếm 35% tổng lỗi, vật nhỏ L3 + L4 chiếm 34% |
| 3 · Chạy thử quy mô nhỏ | Xong | Phát hiện 6 vấn đề, sửa xong. Sau sửa: M2 vòng 3 hơn M0 +4,4 điểm trên val 100 ảnh |
| 4 · Vòng lặp chính thức | Xong | Hệ số trúng của mọi phần điểm yếu từ 1,9 đến 3,0. Quy tắc tự loại bỏ L1 × xe lớn và L2 × car ở vòng 3 |
| 5 · Chấm cuối | Xong | Bảng dưới |

**Kết quả chính** (mAP50, 9 lớp):

| Model | Val 1.000 ảnh | Val đầy đủ 10.000 ảnh |
|---|---:|---:|
| M0 | 50,0 | 48,8 |
| M1 vòng 3 | 49,3 | 49,2 |
| **M2 vòng 3** | **51,1** (+1,1, KTC [+0,0; +2,3]) | **49,5** (+0,7\*) |

**Đối chiếu ngưỡng thành công:** đạt **3/4**.

| # | Kết quả | Đạt? |
|---|---|---|
| 1 | M2 − M0 = +1,1, KTC [+0,0; +2,3]; trên val đầy đủ +0,7\* | Đạt (sát biên) |
| 2 | Nhóm xe lớn (nhắm 3 lượt): recall +1,0 | Chưa đạt |
| 3 | M2 hơn M1 +1,8 | Đạt |
| 4 | Nhóm xe lớn: recall M2 hơn M1 2,0 điểm | Đạt |

**Khác với kế hoạch:**

- Tổng thời gian chạy chính thức khoảng **2 giờ 47 phút**, trong khoảng ước tính. Bước chậm nhất là bootstrap trên val đầy đủ (62 phút, chạy trên 1 nhân CPU).
- Bước chọn ảnh làm đúng, nhưng thêm 1.000 ảnh mỗi vòng với lr nhỏ chưa đủ để giảm chính lỗi được nhắm. Phần cải thiện lan rộng ra nhiều lớp.
- Mọi điểm yếu thuộc lớp yếu đều bị loại vì pool chỉ có khoảng 590 ảnh model thấy lớp yếu, ít hơn 600 ảnh cần.

**Quyết định sau đợt:** dùng fine-tune có replay làm cách cập nhật model mặc định ([QĐ-009](SO_QUYET_DINH.md#qđ-009)). Hướng tiếp theo xem mục 8.5 của [báo cáo chi tiết](bao-cao/BAO_CAO_DOT_CUOI.md#85-hướng-tiếp-theo).
