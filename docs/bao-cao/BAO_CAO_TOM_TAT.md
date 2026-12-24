# M35 · Hard Example Fine-Tuning trên BDD100K

**Báo cáo tóm tắt đợt cuối · Đề xuất: fine-tune theo điểm yếu kết hợp replay dữ liệu cũ**

**Nhóm:** Vạn sự tùy duyên · **Ngày:** 13/12/2026

---

## 1. Tóm tắt đề xuất

**Bối cảnh.** Model nhận diện vật thể (YOLO) cần được cải thiện liên tục bằng dữ liệu có nhãn mới. Chi phí lớn nhất không nằm ở máy train mà ở **công gán nhãn**. Vì vậy cần trả lời hai câu hỏi: nên gán nhãn ảnh nào, và nên fine-tune thế nào để model tốt lên mà không mất đi những gì đã học.

**Đề xuất.** Một quy trình cải thiện model theo vòng, gồm ba thành phần:

1. **Phân tích lỗi có cấu trúc** để xác định điểm yếu của model.
2. **Active learning theo điểm yếu:** tự động chọn từ kho ảnh chưa gán nhãn những ảnh chứa đúng điểm yếu đó, rồi chỉ gán nhãn các ảnh này.
3. **Fine-tune có replay:** mỗi vòng train trên 40% ảnh mới và 60% ảnh cũ, thay vì chỉ train trên ảnh mới như cách truyền thống.

**Kết quả trên bộ dữ liệu BDD100K** (sau 3 vòng, mỗi vòng gán nhãn thêm 1.000 ảnh):

| | Model gốc (M0) | Fine-tune truyền thống | **Phương pháp đề xuất** |
|---|---:|---:|---:|
| mAP50 trên tập val 1.000 ảnh | 50,0 | 49,3 | **51,1** |
| mAP50 trên toàn bộ val 10.000 ảnh | 48,8 | 49,2 | **49,5** |
| Có vòng nào kém hơn M0 không | – | Có (vòng 2: −1,4) | **Không** |

**Khuyến nghị:** áp dụng phương pháp đề xuất làm quy trình fine-tune mặc định. Chi phí gán nhãn bằng cách truyền thống. Chi phí thêm chỉ là thời gian train mỗi vòng dài hơn, cỡ vài phút GPU. Đổi lại, model ổn định hơn qua các vòng và cho kết quả tốt nhất.

---

## 2. Bài toán

Có thể hình dung model như một học sinh đang ôn thi. Muốn học sinh tiến bộ nhanh với ít bài tập nhất, cần biết em ấy đang sai dạng bài nào để luyện đúng dạng đó. Đồng thời phải giữ cho em ấy không quên những dạng bài đã làm tốt.

Trong bài toán thực tế:

- **Dữ liệu:** BDD100K, gần 80.000 ảnh camera hành trình có nhãn. Ảnh gồm nhiều điều kiện ngày/đêm, thời tiết, mật độ giao thông, với 9 lớp vật thể: người đi bộ, người lái xe, ô tô, xe tải, xe buýt, xe máy, xe đạp, đèn giao thông, biển báo.
- **Model:** YOLO11n, một model nhận diện thời gian thực, gọn nhẹ.
- **Chỉ số chính:** **mAP50**, thang 0–100. Chỉ số này đo cùng lúc khả năng tìm đủ vật (recall) và không báo nhầm (precision). Đây là chỉ số chuẩn cho bài toán nhận diện vật thể.

![Ảnh thật trong dữ liệu, kèm khung nhãn: ngày/đêm, mưa/tuyết, đường đông/thưa.](img/du_lieu/du_lieu_da_dang.jpg){width=95%}

Các đợt trước đã chứng minh: chọn ảnh theo điểm yếu của model **tiết kiệm khoảng 2/3 công gán nhãn** so với chọn ngẫu nhiên, vì 1 vòng chọn có chủ đích cho kết quả tốt hơn 3 vòng chọn ngẫu nhiên. Tuy nhiên, khi fine-tune **chỉ trên ảnh khó**, model lại **kém hơn model gốc**. Đợt cuối tập trung giải quyết vấn đề này. Để làm được, trước hết cần nói rõ hai điều: "ảnh khó" cụ thể là gì trong bài toán này (mục 3), và vì sao fine-tune chỉ trên ảnh mới lại làm model kém đi (mục 4).

---

## 3. Hard example là gì

**Hard example** (mẫu khó) là dữ liệu mà **model hiện tại** nhận diện sai hoặc không chắc chắn. Đây là những mẫu model học được nhiều nhất, còn mẫu model đã làm đúng thì gần như không giúp thêm. "Khó" luôn tính theo một model cụ thể: ảnh khó với model hôm nay có thể đã dễ với model sau khi train lại.

Trong dự án, hard example được định nghĩa ở hai cấp:

- **Cấp vật thể:** một vật bị model bỏ sót, gọi nhầm lớp, khoanh lệch khung, hoặc một khung model báo ra mà không có vật thật. Mỗi lỗi được xếp vào 1 trong **8 loại lỗi** (hình dưới).
- **Cấp ảnh:** một ảnh **chưa gán nhãn** trong kho, được model dự đoán là chứa nhiều lỗi **thuộc điểm yếu đang cần sửa**, hoặc là ảnh model đang phân vân. Đây là những ảnh được chọn để gán nhãn.

![Tám loại lỗi dùng để phân tích, mỗi ô là một lỗi thật của model gốc. Xanh: nhãn thật; đỏ nét đứt: dự đoán của model.](img/du_lieu/tam_loai_loi_minh_hoa.jpg){width=100%}

Hai điểm khác với cách hiểu thông thường:

1. **Chọn mà không cần nhãn.** Ảnh trong kho chưa có nhãn, nên không thể đếm lỗi thật. Hệ thống **ước lượng** độ khó từ chính dự đoán của model, rồi kiểm chứng sau khi gán nhãn bằng **hệ số trúng**.
2. **Khó phải là khó có ích.** Ảnh toàn vật thể cực nhỏ ở xa thì rất khó, nhưng thêm ảnh như vậy gần như không cải thiện được model. Vì vậy hard example luôn gắn với **điểm yếu có thể sửa bằng dữ liệu**, đã được xếp ưu tiên.

Định nghĩa này trả lời câu hỏi **gán nhãn ảnh nào**. Câu hỏi còn lại là **train trên các ảnh đó thế nào**, và đó là chỗ cách làm truyền thống gặp vấn đề.

---

## 4. Fine-tune truyền thống và vấn đề "quên"

![So sánh hai cách](img/so_sanh_hai_cach.png)

**Fine-tune truyền thống** là cách làm phổ biến nhất:

1. Lấy model đang chạy.
2. Gán nhãn một lô dữ liệu mới, thường là ảnh ngẫu nhiên hoặc ảnh model đang làm sai.
3. Train tiếp model **chỉ trên lô dữ liệu mới** đó.

Cách này đơn giản, nhanh và rẻ, nhưng có một rủi ro đã được ghi nhận rộng rãi: **catastrophic forgetting** (quên thảm khốc). Model điều chỉnh trọng số để khớp dữ liệu mới, và trong quá trình đó đánh mất một phần những gì đã học trước. Rủi ro này lớn nhất ở các **lớp hiếm** như xe máy và xe đạp, vì lô dữ liệu mới thường có rất ít mẫu của chúng.

**Phương pháp đề xuất** khác cách truyền thống ở 3 điểm:

| | Fine-tune truyền thống | Phương pháp đề xuất |
|---|---|---|
| Chọn ảnh để gán nhãn | Ngẫu nhiên, hoặc theo cảm tính | **Active learning theo điểm yếu:** model tự chấm điểm ảnh chưa gán nhãn, ưu tiên ảnh chứa đúng loại lỗi cần sửa |
| Xác định cần sửa gì | Không có bước riêng | **Phân tích 8 loại lỗi** (nhầm lớp, hộp lệch, sót vật nhỏ, sót vật bị che, báo nhầm…) theo từng nhóm lớp, xếp ưu tiên theo mức ảnh hưởng, khả năng sửa và mức quan trọng với an toàn |
| Dữ liệu fine-tune | Chỉ dữ liệu mới | **40% dữ liệu mới + 60% dữ liệu cũ (replay)** |

Để đo đúng tác dụng của replay, nhóm chạy hai nhánh song song với **cùng cách chọn ảnh và cùng thiết lập train**. Hai nhánh chỉ khác nhau ở việc fine-tune có replay hay không. Nhánh không replay được gọi là "fine-tune truyền thống" trong báo cáo này.

Mục 5 mô tả chi tiết phương pháp đề xuất: hard example ở mục 3 được tìm ra thế nào, và replay ở mục 4 được đưa vào bước nào.

---

## 5. Phương pháp đề xuất

Phương pháp gồm hai phần: chuẩn bị dữ liệu một lần (5.1), rồi lặp một vòng 4 bước (5.2). Trong vòng lặp, bước 1–3 tìm và kiểm chứng hard example, bước 4 fine-tune có replay.

### 5.1 Chuẩn bị dữ liệu

| Tập | Số ảnh | Vai trò |
|---|---:|---|
| Train | 7.000 | Train model gốc M0. Đây cũng là nguồn dữ liệu cũ để replay |
| Test | 3.000 | Phân tích lỗi và chọn checkpoint sau mỗi vòng |
| Pool | 10.000 | Kho ảnh "chưa gán nhãn" (nhãn bị ẩn, chỉ mở khi ảnh được chọn) |
| Val | 1.000 (+ toàn bộ 10.000) | Chấm điểm cuối, **niêm phong** trong suốt quá trình |

- Các tập được **chia phân tầng** theo thời điểm, thời tiết và mật độ (27 nhóm), nên mỗi tập có cùng phân bố với toàn bộ dữ liệu, sai lệch khoảng 0,1%.
- Tập dùng để ra quyết định (test) **tách hoàn toàn** khỏi tập chấm điểm cuối (val). Val lấy từ một nguồn ảnh khác, nên kết quả không bị thổi phồng.

### 5.2 Vòng lặp cải thiện (3 vòng)

1. **Phân tích lỗi (hard example cấp vật thể).** Chạy model trên tập test, phân mỗi lỗi vào 1 trong 8 loại, rồi tính điểm ưu tiên cho từng cặp *loại lỗi × nhóm lớp*. Nhóm chốt 2 điểm yếu theo bộ quy tắc cố định. Quy tắc có cơ chế tự loại điểm yếu đã nhắm 2 vòng mà không cải thiện.
2. **Chọn ảnh, không cần nhãn (hard example cấp ảnh).** Từ pool chọn 1.000 ảnh chứa nhiều lỗi thuộc 2 điểm yếu vừa chốt:
   - 60% theo điểm yếu: mỗi loại lỗi có cách chấm riêng dựa trên dự đoán của model. Ví dụ, với lỗi nhầm lớp, chọn ảnh mà model đặt hai nhãn khác nhau lên cùng một vật.
   - 30% theo độ bất định của model.
   - 10% ngẫu nhiên.
   - Có thêm bước lọc đa dạng để không dồn vào một kiểu ảnh.
3. **Gán nhãn và đo hệ số trúng.** Mở nhãn 1.000 ảnh đã chọn, đo xem chúng chứa lỗi mục tiêu nhiều gấp bao nhiêu lần trung bình. Đây là chỉ số kiểm soát chất lượng của bước chọn ảnh.
4. **Fine-tune có replay.** Train 12 epoch trên 1.000 ảnh mới và 1.500 ảnh cũ. Learning rate nhỏ, giữ cố định phần backbone để hạn chế "sốc" khi train tiếp.

### 5.3 Kiểm chứng trước khi chạy chính thức

Toàn bộ quy trình được chạy thử ở **quy mô nhỏ** trên máy nội bộ trước khi thuê GPU. Lần chạy thử phát hiện và sửa 3 vấn đề chính:

- **Ảnh được chọn chưa đúng loại lỗi.** Đã sửa bằng cách chấm điểm riêng cho từng loại lỗi và đo hệ số trúng.
- **Model tụt điểm ngay vòng đầu khi fine-tune.** Đã sửa bằng learning rate nhỏ hơn và giữ cố định backbone.
- **Một điểm yếu bị nhắm lặp lại dù không cải thiện.** Đã sửa bằng quy tắc tự loại.

Sau khi sửa, phương pháp đề xuất hơn M0 4,4 điểm mAP50 ở quy mô nhỏ. Nhóm khi đó mới chuyển sang chạy chính thức, với kết quả ở mục 6.

---

## 6. Kết quả

Kết quả được trình bày theo đúng các câu hỏi đặt ra từ đầu: model có tốt hơn không (6.1), replay có tránh được việc quên như mục 4 lo ngại không (6.2), và bước chọn hard example có trúng không (6.3).

### 6.1 Hiệu quả tổng thể

![Kết quả so với M0](img/don_gian_ket_qua.png)

- Phương pháp đề xuất cho **mAP50 cao nhất trên cả hai tập chấm**:
  - Hơn M0 **+1,1** điểm trên val 1.000 ảnh và **+0,7** điểm trên val 10.000 ảnh. Cả hai mức đều có ý nghĩa thống kê theo bootstrap 1.000 lần; trên val 1.000 ảnh thì sát ngưỡng.
  - Hơn fine-tune truyền thống **+1,8** điểm trên val 1.000 ảnh.
- **Cải thiện trải rộng.** Trên 10.000 ảnh, AP tăng có ý nghĩa ở pedestrian, car, truck, bus, bicycle và traffic sign. Recall tăng (+0,5) mà precision không giảm. Nói cách khác, model tìm được nhiều vật hơn mà không báo nhầm nhiều hơn.

![Ví dụ trên cùng ảnh: model sau 3 vòng tìm thêm 3 vật ở mỗi ảnh, số báo nhầm không đổi. Xanh: tìm đúng; đỏ nét đứt: bị sót; vàng: báo nhầm.](img/du_lieu/m0_vs_m2.jpg){width=90%}

### 6.2 Độ ổn định qua các vòng: tác dụng của replay

![mAP50 qua từng vòng](img/don_gian_qua_vong.png)

- **Fine-tune truyền thống không ổn định.** Ở vòng 2, mAP50 tụt xuống 48,6, thấp hơn M0. AP của xe máy giảm 9,9 điểm chỉ sau một vòng: đúng hiện tượng catastrophic forgetting ở lớp hiếm.
- **Phương pháp đề xuất không vòng nào thấp hơn M0.** Các lớp hiếm còn tăng ở vòng cuối (rider +2,9; motorcycle +2,5 AP).

Trong vận hành thực tế, model thường được cập nhật định kỳ. Vì vậy **độ ổn định quan trọng không kém mức tăng điểm**: một bản cập nhật làm model kém đi là rủi ro không chấp nhận được.

### 6.3 Hiệu quả của bước chọn ảnh

![Hệ số trúng](img/don_gian_chon_trung.png)

Ở cả 3 vòng, ảnh được chọn chứa lỗi mục tiêu **nhiều gấp 2,0 đến 3,0 lần** trung bình, trong khi chọn ngẫu nhiên chỉ ở mức ×1. Bước này hoàn toàn không cần nhãn. Như vậy **ngân sách gán nhãn được dồn vào đúng những ảnh có giá trị nhất**.

![Ví dụ ảnh được hệ thống chọn mà không nhìn nhãn: vòng 1 nhắm xe tải/buýt bị nhầm lớp, vòng 3 nhắm người đi bộ nhỏ ở xa.](img/du_lieu/anh_duoc_chon.jpg){width=100%}

---

## 7. Đánh giá: điểm mạnh, điểm yếu và có đáng đánh đổi không

Dựa trên kết quả ở mục 6, phần này cân cái được và cái mất của phương pháp đề xuất so với fine-tune truyền thống.

### 7.1 Điểm mạnh

1. **Ổn định:** không vòng nào làm model kém đi. Đây là điều kiện cần để đưa quy trình vào cập nhật model định kỳ.
2. **Chất lượng tốt nhất:** mAP50 cao nhất. Cải thiện có ý nghĩa thống kê trên 10.000 ảnh độc lập.
3. **Tiết kiệm công gán nhãn:** chọn ảnh có chủ đích, trúng lỗi mục tiêu gấp 2–3 lần. Các đợt trước ước tính tiết kiệm khoảng 2/3 số ảnh cần gán nhãn so với chọn ngẫu nhiên.
4. **Minh bạch và kiểm soát được:** mỗi vòng có phiếu phân tích lỗi, lý do chốt điểm yếu và hệ số trúng. Nhờ vậy biết chính xác quy trình đang tốt hay hỏng ở khâu nào.
5. **Tự động hóa được:** quy tắc chốt điểm yếu đã được viết thành luật cố định. Quy trình có thể chạy không cần người can thiệp; toàn bộ phần chạy chính thức mất chưa tới 3 giờ trên một GPU.

### 7.2 Điểm yếu và rủi ro

1. **Chi phí train cao hơn mỗi vòng.** Dữ liệu fine-tune lớn gấp 2,5 lần (2.500 ảnh so với 1.000 ảnh), nên thời gian train mỗi vòng tăng tương ứng. Ở quy mô thử nghiệm, mỗi lần fine-tune chỉ mất 4–6 phút trên một GPU.
2. **Cần lưu trữ dữ liệu cũ có nhãn** để replay.
3. **Chưa sửa dứt điểm đúng lỗi được nhắm.** Chọn ảnh thì trúng, nhưng với 1.000 ảnh mỗi vòng, mức giảm của chính lỗi mục tiêu chưa rõ. Cải thiện phân bố rộng ra nhiều lớp thay vì tập trung. Kết quả đạt **3/4 tiêu chí** đặt trước: recall nhóm xe lớn chỉ tăng +1,0, chưa đạt mức +3.
4. **Mức tăng tuyệt đối còn khiêm tốn** (khoảng 1 điểm mAP50). Mới chạy một lần, cần lặp lại với vài seed để khẳng định.
5. **Chưa tách hết nguyên nhân.** Một phần lợi thế có thể đến từ việc model được train nhiều bước hơn, không hoàn toàn do replay.

### 7.3 Có đáng đánh đổi không?

| Khoản | Truyền thống | Đề xuất | Đánh giá |
|---|---|---|---|
| Chi phí gán nhãn | 1.000 ảnh/vòng | 1.000 ảnh/vòng | **Như nhau.** Đây là khoản chi phí lớn nhất |
| Chi phí GPU | ~1× | ~2,5× mỗi vòng (vài phút) | Tăng, nhưng nhỏ so với chi phí gán nhãn |
| Lưu trữ | Không cần dữ liệu cũ | Cần giữ dữ liệu cũ | Thường đã có sẵn |
| Chất lượng cuối | 49,3 mAP50 | **51,1 mAP50** | Đề xuất tốt hơn |
| Rủi ro model kém đi sau cập nhật | **Có** (vòng 2) | **Không** | Đề xuất an toàn hơn |

**Kết luận: đáng đánh đổi.** Khoản chi tăng thêm (thời gian GPU) rẻ và dễ dự đoán. Khoản tiết kiệm được (công gán nhãn) và rủi ro tránh được (model xuống cấp sau cập nhật, đặc biệt ở lớp hiếm) đều có giá trị lớn hơn nhiều.

---

## 8. Khuyến nghị và bước tiếp theo

Từ đánh giá ở mục 7, nhóm đưa ra khuyến nghị sau.

**Khuyến nghị:**

1. Dùng **fine-tune có replay (60% cũ + 40% mới)** làm cách cập nhật model mặc định, thay cho fine-tune chỉ trên dữ liệu mới.
2. Dùng **active learning theo điểm yếu** để quyết định gán nhãn ảnh nào, kèm chỉ số hệ số trúng để giám sát chất lượng.

**Bước tiếp theo đề xuất:**

- **Tăng cường độ học trên đúng điểm yếu** (nhiều ảnh hơn mỗi vòng, hoặc đặt trọng số loss cao hơn cho vật thuộc điểm yếu), để biến "chọn trúng" thành "sửa được".
- **Mở rộng pool** sang toàn bộ dữ liệu chưa dùng, để có đủ ảnh các lớp hiếm (xe máy, xe đạp, rider).
- **Chạy lại với 2–3 seed** và thêm một nhánh đối chứng có cùng số bước train, để định lượng chính xác đóng góp của replay.
- **Vật thể nhỏ ở xa** chiếm khoảng 1/3 lỗi và khó sửa bằng thêm dữ liệu. Nên xử lý bằng độ phân giải cao hơn hoặc suy luận theo ô ảnh (tiling). Các đợt trước, tiling đã tăng recall vật nhỏ từ 31% lên 52%.

---

*Số liệu đầy đủ, cách tính và quyết định từng vòng có trong "Báo cáo chi tiết đợt cuối".*
