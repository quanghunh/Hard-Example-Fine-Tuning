# Vấn đề đã gặp

Những vấn đề gặp trong lúc làm mà **chưa có sẵn cách xử lý**: vấn đề dữ liệu, vấn đề huấn luyện, và pain point về công cụ.

Ghi ngay khi gặp, kể cả lúc chưa biết xử lý thế nào. Vấn đề không được ghi lại thì mỗi người sẽ tự xử lý theo một kiểu. Đó là nguồn lớn nhất của kết quả không nhất quán.

> Các vấn đề của dự án M35 (fine-tune YOLO trên BDD100K). Tuần 4 là đợt đầu, tuần 5 là đợt trước, tuần 6 là đợt cuối. Mẫu trống để copy nằm cuối file.

## Danh sách

| Mã | Tóm tắt | Loại | Phát hiện ở | Trạng thái | Kết quả |
|---|---|---|---|---|---|
| [P-001](#p-001) | Trang tải BDD100K chính thức trả lỗi 403 | Vấn đề dữ liệu | Tuần 4 | ✅ Đã chốt | [QĐ-001](SO_QUYET_DINH.md#qđ-001) |
| [P-002](#p-002) | Fine-tune một lần chỉ trên ảnh khó làm model kém hơn M0 | Vấn đề huấn luyện | Tuần 4 | ✅ Đã chốt | [QĐ-004](SO_QUYET_DINH.md#qđ-004), [QĐ-008](SO_QUYET_DINH.md#qđ-008) |
| [P-003](#p-003) | Chia ngẫu nhiên nên lớp hiếm gần như không có ảnh | Vấn đề dữ liệu | Tuần 4 | ✅ Đã chốt | [QĐ-002](SO_QUYET_DINH.md#qđ-002) |
| [P-004](#p-004) | Tập đánh giá chọn bằng lỗi của M0 nên thiên vị | Vấn đề đánh giá | Tuần 4 | ✅ Đã chốt | [QĐ-003](SO_QUYET_DINH.md#qđ-003) |
| [P-005](#p-005) | File nhãn train 1,45 GB không nạp nổi vào RAM | Pain point công cụ | Tuần 5 | 🛠️ Làm tool | [`bdd_stream.py`](../src/bdd_stream.py) |
| [P-006](#p-006) | Vật nhỏ hơn 16 px bị sót do độ phân giải, thêm ảnh không giúp | Vấn đề huấn luyện | Tuần 5 | ✅ Đã chốt | [QĐ-006](SO_QUYET_DINH.md#qđ-006) |
| [P-007](#p-007) | Chạy thử: chọn điểm yếu tự động lặp lại một lỗi không giảm, ảnh chọn chưa trúng | Vấn đề phương pháp | Tuần 6 | ✅ Đã chốt | [QĐ-007](SO_QUYET_DINH.md#qđ-007) |
| [P-008](#p-008) | Ổ `/workspace` trên RunPod chậm, GPU rảnh phần lớn thời gian | Pain point công cụ | Tuần 6 | ✅ Đã xử lý | Chạy ở ổ cục bộ của pod |

**Loại**

| Loại | Nghĩa là |
|---|---|
| Vấn đề dữ liệu | Nguồn dữ liệu, cách chia tập, phân bố lớp |
| Vấn đề huấn luyện | Model học sai, quên, không cải thiện |
| Vấn đề đánh giá | Cách chấm có thể cho kết quả sai lệch |
| Vấn đề phương pháp | Công thức chọn ảnh hoặc quy tắc chọn điểm yếu chưa làm đúng việc |
| Pain point công cụ | Cách làm rõ, nhưng công cụ chậm hoặc dễ sai |

**Trạng thái:** 🔴 Mở · 🗣️ Đang bàn · ✅ Đã chốt (trỏ sang QĐ) · 🛠️ Làm tool (trỏ sang `src/`) · ⚪ Bỏ (ghi lý do)

---

## P-001

**Trang tải BDD100K chính thức trả lỗi 403**

- **Loại:** Vấn đề dữ liệu
- **Phát hiện:** tuần 4
- **Mô tả:** Trang tải chính thức của Berkeley trả 403. Không tải được ảnh và nhãn từ nguồn gốc.
- **Các hướng đã thử:**
  1. Dataset Ninja: đủ ảnh, nhưng nhãn ở định dạng Supervisely, tên lớp khác bản gốc, link tải có lúc bị khoá vì quá băng thông.
  2. Hugging Face: chỉ có khoảng 10–20 nghìn ảnh val, không đủ.
  3. Ảnh 100K và file nhãn JSON gốc (`bdd100k_labels_images_{train,val}.json`) từ Kaggle.
- **Kết quả:** ✅ [QĐ-001](SO_QUYET_DINH.md#qđ-001). Đã kiểm tra: val 10.000/10.000 ảnh khớp nhãn; train 69.863 nhãn khớp ảnh, 137 ảnh không có nhãn.

## P-002

**Fine-tune một lần chỉ trên ảnh khó làm model kém hơn M0**

- **Loại:** Vấn đề huấn luyện
- **Phát hiện:** tuần 4 (đợt đầu)
- **Mô tả:** Sau khi fine-tune trên ảnh khó, mAP50 giảm từ 32,6 xuống 31,6. Model tụt ngay ở epoch đầu.
- **Nguyên nhân tìm được:**
  1. Learning rate khi fine-tune cao hơn khoảng 25 lần so với cuối quá trình train M0, và đổi optimizer.
  2. Tập fine-tune nhỏ và lệch hẳn về ca khó, nên model quên phần còn lại (*catastrophic forgetting*).
- **Kết quả:** ✅ Tuần 5 train tiếp trên toàn bộ dữ liệu đã có, cùng optimizer, có warmup ([QĐ-004](SO_QUYET_DINH.md#qđ-004)). Đợt cuối so sánh trực tiếp "chỉ ảnh mới" với "60% cũ + 40% mới" ([QĐ-008](SO_QUYET_DINH.md#qđ-008)).

## P-003

**Chia ngẫu nhiên nên lớp hiếm gần như không có ảnh**

- **Loại:** Vấn đề dữ liệu
- **Phát hiện:** tuần 4
- **Mô tả:** Xe máy chỉ chiếm 0,23% số vật trong BDD100K. Chia ngẫu nhiên làm tập train và tập chấm lệch nhau về ngày/đêm, thời tiết, mật độ, và lớp yếu gần như không có ảnh để học.
- **Kết quả:** ✅ [QĐ-002](SO_QUYET_DINH.md#qđ-002): khảo sát toàn bộ kho rồi chia theo 27 tầng.

## P-004

**Tập đánh giá chọn bằng lỗi của M0 nên thiên vị**

- **Loại:** Vấn đề đánh giá
- **Phát hiện:** tuần 4
- **Mô tả:** "Hard subset" của đợt đầu được chọn bằng chính lỗi của M0. Chấm trên tập đó thì có lợi cho model nào học đúng những ảnh này, không phản ánh chất lượng thật.
- **Kết quả:** ✅ [QĐ-003](SO_QUYET_DINH.md#qđ-003): tập ra quyết định (test) tách hẳn khỏi tập chấm cuối (val niêm phong).

## P-005

**File nhãn train 1,45 GB không nạp nổi vào RAM**

- **Loại:** Pain point công cụ
- **Phát hiện:** tuần 5
- **Mô tả:** `json.load` nạp cả file nhãn train vào bộ nhớ, vượt RAM của máy ảo dùng để xử lý dữ liệu.
- **Hướng xử lý:** đọc file JSON theo từng phần, mỗi lần một ảnh.
- **Kết quả:** 🛠️ Đã làm tool `bdd_stream.py` trong [`src/`](../src/). Khảo sát 79.863 ảnh có nhãn mất khoảng 3 phút.

## P-006

**Vật nhỏ hơn 16 px bị sót do độ phân giải, thêm ảnh không giúp**

- **Loại:** Vấn đề huấn luyện
- **Phát hiện:** tuần 5
- **Mô tả:** 78% vật bị sót ở đợt đầu nhỏ hơn 32 px. Thêm ảnh có nhiều vật rất nhỏ không làm recall của nhóm này tăng đáng kể, vì vật chỉ còn vài pixel sau khi thu nhỏ ảnh.
- **Kết quả:** ✅ Train ở 960 px. Khi xếp ưu tiên điểm yếu, lỗi < 16 px bị đánh dấu "khó sửa bằng thêm ảnh" ([QĐ-006](SO_QUYET_DINH.md#qđ-006)). Tuần 5 thử cắt ảnh thành ô khi dự đoán: recall vật < 16 px tăng từ 31% lên 52%, đổi lại dự đoán chậm khoảng 5 lần.

## P-007

**Chạy thử: chọn điểm yếu tự động lặp lại một lỗi không giảm, ảnh chọn chưa trúng**

- **Loại:** Vấn đề phương pháp
- **Phát hiện:** tuần 6, lần chạy thử quy mô nhỏ
- **Mô tả:**
  - Quy tắc tự động chọn "nhầm lớp × xe lớn" cả 3 vòng dù lỗi không giảm. Ảnh chọn cho lỗi này chỉ trúng ×1,3, dưới ngưỡng ×1,5.
  - Điểm chọn ảnh chung (tổng độ tin cậy của nhóm lớp) không phân biệt loại lỗi.
  - Cả hai nhánh tụt khoảng 2,5 điểm ngay vòng đầu.
- **Kết quả:** ✅ [QĐ-007](SO_QUYET_DINH.md#qđ-007). Sau khi sửa, ở quy mô nhỏ M2 hơn M0 +4,4 điểm mAP50 (trước khi sửa là +2,7).

## P-008

**Ổ `/workspace` trên RunPod chậm, GPU rảnh phần lớn thời gian**

- **Loại:** Pain point công cụ
- **Phát hiện:** tuần 6, lúc chạy chính thức
- **Mô tả:** Thư mục `/workspace` của pod là ổ mạng, đọc ảnh rất chậm nên GPU gần như không chạy.
- **Hướng xử lý:** chép gói dữ liệu vào ổ cục bộ của pod, tăng số worker lên 12, sao lưu kết quả về `/workspace` mỗi 10 phút.
- **Kết quả:** ✅ Đã xử lý: khoảng 45 giây/epoch, GPU dùng khoảng 65%.

---

## Mẫu để copy

```markdown
## P-NNN

**Tóm tắt một dòng**

- **Loại:** Vấn đề dữ liệu | Vấn đề huấn luyện | Vấn đề đánh giá | Vấn đề phương pháp | Pain point công cụ
- **Người phát hiện:** @ · dd/mm/yyyy
- **File kết quả:** (bỏ trống nếu không có)
- **Mô tả:**
- **Các cách hiểu:** (với pain point công cụ thì ghi **Hướng đang cân nhắc:**)
  1.
  2.
- **Xử lý tạm trong lúc chờ:**
- **Kết quả:** 🔴 Mở
```

Nhớ thêm một dòng vào bảng **Danh sách** ở đầu file.
