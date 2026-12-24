# Sổ quyết định

Ghi lại những gì nhóm đã chốt, và **vì sao**. Ba tuần sau không ai còn nhớ vì sao dữ liệu được chia hay model được train theo cách này, người mới vào nhóm lại càng không.

**Quyết định đã ghi thì không sửa nội dung.** Đổi ý thì ghi một quyết định mới, và chuyển trạng thái quyết định cũ thành *Bị thay bởi QĐ-xxx*. Nhờ vậy vẫn truy được vì sao các kết quả cũ được làm theo cách cũ.

> Sổ ghi các quyết định của dự án M35. Tuần 4 là đợt đầu, tuần 5 là đợt trước, tuần 6 là đợt cuối. Mẫu trống để copy nằm cuối file.

## Danh sách

| Mã | Quyết định | Ngày | Xuất phát từ | Trạng thái |
|---|---|---|---|---|
| [QĐ-001](#qđ-001) | Dùng ảnh BDD100K 100K và file nhãn JSON gốc | 08/12/2026 | [P-001](VAN_DE.md#p-001) | Hiệu lực |
| [QĐ-002](#qđ-002) | Khảo sát kho rồi chia tập theo 27 tầng, n_s = N × K_s / K | 09/12/2026 | [P-003](VAN_DE.md#p-003) | Hiệu lực |
| [QĐ-003](#qđ-003) | Tách tập ra quyết định (test) khỏi tập chấm cuối (val niêm phong) | 12/12/2026 | [P-004](VAN_DE.md#p-004) | Hiệu lực |
| [QĐ-004](#qđ-004) | Train ở 960 px, M0 đủ 60 epoch, fine-tune cùng optimizer và có warmup | 09/12/2026 | [P-002](VAN_DE.md#p-002) | Hiệu lực |
| [QĐ-005](#qđ-005) | Chọn ảnh không nhìn nhãn: 60% theo điểm yếu, 30% độ bất định, 10% ngẫu nhiên | 09/12/2026 | Plan cải thiện | Hiệu lực |
| [QĐ-006](#qđ-006) | Phân lỗi thành 8 loại L1–L8 và xếp ưu tiên điểm yếu | 12/12/2026 | [P-006](VAN_DE.md#p-006) | Hiệu lực |
| [QĐ-007](#qđ-007) | Sáu chỉnh sửa sau lần chạy thử, quy tắc chốt điểm yếu cố định | 12/12/2026 | [P-007](VAN_DE.md#p-007) | Hiệu lực |
| [QĐ-008](#qđ-008) | So sánh M2 (60% cũ + 40% mới) với M1 (chỉ ảnh mới), 3 vòng | 12/12/2026 | [P-002](VAN_DE.md#p-002) | Hiệu lực |
| [QĐ-009](#qđ-009) | Đề xuất dùng fine-tune có replay làm cách cập nhật model mặc định | 13/12/2026 | Kết quả đợt cuối | Hiệu lực |

**Trạng thái:** Hiệu lực · Bị thay bởi QĐ-xxx · Huỷ (ghi lý do)

---

## QĐ-001

**Dùng ảnh BDD100K 100K và file nhãn JSON gốc**

- **Ngày:** 08/12/2026
- **Xuất phát từ:** [P-001](VAN_DE.md#p-001)
- **Bối cảnh:** Trang tải chính thức trả 403. Cần một nguồn có đủ ảnh và nhãn gốc, kèm thông tin thời tiết, thời điểm, cảnh.
- **Các phương án đã cân nhắc:**
  1. *Dataset Ninja.* Đủ ảnh, nhưng định dạng và tên lớp khác bản gốc, link tải không ổn định. Loại.
  2. *Hugging Face.* Chỉ có một phần nhỏ ảnh val. Loại.
  3. *Ảnh 100K và file nhãn `bdd100k_labels_images_{train,val}.json`.* Giữ nguyên định dạng gốc, có đủ thuộc tính ảnh. **Chọn.**
- **Quyết định:** Dùng ảnh 100K (train 70.000, val 10.000) và file nhãn JSON gốc. Tập test BDD không có nhãn công khai, nên mọi tập chấm lấy từ train và val. Dữ liệu dùng cho nghiên cứu và giáo dục, trích dẫn Yu et al., CVPR 2020.
- **Trạng thái:** Hiệu lực

## QĐ-002

**Khảo sát kho rồi chia tập theo 27 tầng, n_s = N × K_s / K**

- **Ngày:** 09/12/2026
- **Xuất phát từ:** [P-003](VAN_DE.md#p-003)
- **Bối cảnh:** Chia ngẫu nhiên làm các tập lệch phân bố nhau và lớp hiếm gần như biến mất.
- **Các phương án đã cân nhắc:**
  1. *Chia ngẫu nhiên.* Đơn giản, nhưng lệch phân bố. Loại.
  2. *Chia theo tầng.* Tầng = thời điểm (3) × thời tiết (3) × mật độ (3). Mỗi tầng s lấy n_s = N × K_s / K ảnh, với K_s là số ảnh của tầng trong kho, K là tổng số ảnh, N là cỡ tập cần lấy. **Chọn.**
- **Quyết định:** Khảo sát toàn bộ 79.863 ảnh có nhãn trước, rồi chia theo 27 tầng. Tỉ lệ các tầng ở mỗi tập khớp với kho, sai lệch khoảng 0,1 điểm %. Đợt cuối chia train 7.000 / test 3.000 / pool 10.000 (từ BDD train) và val 1.000 (từ BDD val).
- **Trạng thái:** Hiệu lực

## QĐ-003

**Tách tập ra quyết định (test) khỏi tập chấm cuối (val niêm phong)**

- **Ngày:** 12/12/2026
- **Xuất phát từ:** [P-004](VAN_DE.md#p-004)
- **Bối cảnh:** Nếu cùng một tập vừa dùng để chọn checkpoint, chọn điểm yếu, vừa dùng để chấm cuối, kết quả sẽ bị thổi phồng.
- **Các phương án đã cân nhắc:**
  1. *Phương án A:* test (3.000 ảnh, từ BDD train) để chọn checkpoint và phân tích lỗi; val (từ BDD val) niêm phong, chỉ chấm một lần ở cuối. **Chọn.**
  2. *Phương án B:* dùng chung một tập cho cả hai việc. Loại.
- **Quyết định:** Theo phương án A. Ngoài val 1.000 ảnh, chấm thêm trên toàn bộ 10.000 ảnh val để kết luận chắc hơn với lớp hiếm.
- **Trạng thái:** Hiệu lực

## QĐ-004

**Train ở 960 px, M0 đủ 60 epoch, fine-tune cùng optimizer và có warmup**

- **Ngày:** 09/12/2026
- **Xuất phát từ:** [P-002](VAN_DE.md#p-002), [P-006](VAN_DE.md#p-006)
- **Bối cảnh:** Đợt đầu train ở 640 px nên vật nhỏ bị sót nhiều; M0 dừng sớm khi chưa hội tụ; fine-tune bị "sốc" learning rate.
- **Quyết định:**
  - YOLO11n, ảnh 960 px, AdamW.
  - M0 train đủ 60 epoch (không dừng sớm), chọn checkpoint tốt nhất theo test.
  - Fine-tune dùng cùng optimizer, learning rate nhỏ, có warmup. Đợt cuối thêm: lr0 1e-4, warmup 2 epoch, giữ cố định 10 lớp đầu (backbone), xem [QĐ-007](#qđ-007).
- **Trạng thái:** Hiệu lực

## QĐ-005

**Chọn ảnh không nhìn nhãn: 60% theo điểm yếu, 30% độ bất định, 10% ngẫu nhiên**

- **Ngày:** 09/12/2026
- **Xuất phát từ:** Plan cải thiện (tuần 5)
- **Bối cảnh:** Trong thực tế ảnh mới chưa có nhãn, nên không thể đếm lỗi thật trước khi chọn. Đợt đầu chọn ảnh bằng số lỗi thật (FN + 0,5 × FP), tức là cần nhãn trước.
- **Quyết định:**
  - Mỗi vòng chọn ảnh từ pool chỉ dựa trên dự đoán của model hiện tại.
  - 60% theo 2 điểm yếu (đợt cuối: 300 ảnh mỗi điểm yếu), 30% theo độ bất định, 10% ngẫu nhiên.
  - Lấy dư ứng viên gấp 4 lần, rồi lọc đa dạng (k-center), không tầng nào chiếm quá 40%.
  - Sau khi mở nhãn, đo **hệ số trúng**: số lỗi đúng loại mỗi ảnh so với trung bình. Từ ×1,5 trở lên là trúng.
- **Trạng thái:** Hiệu lực

## QĐ-006

**Phân lỗi thành 8 loại L1–L8 và xếp ưu tiên điểm yếu**

- **Ngày:** 12/12/2026
- **Xuất phát từ:** [P-006](VAN_DE.md#p-006); "điểm yếu" ở tuần 5 mới chỉ là một nhóm lớp, chưa nói model sai kiểu gì.
- **Quyết định:**
  - Mỗi lỗi (độ tin cậy 0,25, IoU 0,5) được gán đúng một loại: L1 nhầm lớp, L2 hộp lệch (IoU 0,1–0,5), L3 sót vật < 16 px, L4 sót vật 16–32 px, L5 sót vật bị che/cắt, L6 sót do đêm/trời xấu, L7 sót vật rõ, L8 báo nhầm.
  - Điểm yếu = một cặp *loại lỗi × nhóm lớp* (pedestrian, lớp yếu, car, xe lớn, traffic light, traffic sign).
  - Điểm ưu tiên = mức ảnh hưởng × khả năng sửa bằng dữ liệu × mức quan trọng với an toàn.
  - Loại điểm yếu có dưới 30 lỗi, không vượt tỉ lệ lỗi chung, hoặc pool không đủ 2 × 300 ảnh cho nó.
- **Trạng thái:** Hiệu lực

## QĐ-007

**Sáu chỉnh sửa sau lần chạy thử, quy tắc chốt điểm yếu cố định**

- **Ngày:** 12/12/2026
- **Xuất phát từ:** [P-007](VAN_DE.md#p-007)
- **Quyết định:**
  - Mỗi loại lỗi có công thức chấm điểm ảnh riêng, không cần nhãn. Ví dụ, L1 chọn ảnh có hai hộp khác lớp chồng lên cùng một vật.
  - Đo hệ số trúng sau mỗi lần chọn.
  - Fine-tune: lr0 1e-4, warmup 2, giữ cố định backbone (freeze 10), 12 epoch.
  - Mỗi vòng có phiếu phân tích. Nhóm chốt điểm yếu theo bộ quy tắc viết sẵn:
    1. Loại điểm yếu đã nhắm từ 2 vòng mà lỗi chưa giảm ít nhất 5%.
    2. Loại điểm yếu vừa nhắm mà hệ số trúng < ×1,5 và lỗi không giảm.
    3. Nhóm lớp đang tụt recall ≥ 1 điểm so với M0 được nhân ưu tiên × 1,5.
    4. Chọn 2 điểm yếu thuộc 2 nhóm lớp khác nhau, tối đa 1 điểm yếu vật nhỏ (L3 hoặc L4).
- **Kết quả áp dụng:** vòng 1 và 2 chốt L1 × xe lớn và L2 × car; vòng 3 quy tắc 1 loại hai điểm yếu này, chốt L4 × pedestrian và L5 × xe lớn.
- **Trạng thái:** Hiệu lực

## QĐ-008

**So sánh M2 (60% cũ + 40% mới) với M1 (chỉ ảnh mới), 3 vòng**

- **Ngày:** 12/12/2026
- **Xuất phát từ:** [P-002](VAN_DE.md#p-002)
- **Bối cảnh:** Tuần 5 đã chứng minh chọn theo điểm yếu tốt hơn chọn ngẫu nhiên, nên bỏ nhánh Random và Oracle. Câu hỏi còn lại: fine-tune có cần ôn lại dữ liệu cũ không.
- **Quyết định:**
  - M2: mỗi vòng fine-tune trên 1.000 ảnh mới + 1.500 ảnh cũ (40% / 60%).
  - M1: fine-tune chỉ trên 1.000 ảnh mới, có vòng lặp chọn ảnh riêng, tự lấy 2 điểm yếu có ưu tiên cao nhất.
  - Cùng công thức chọn ảnh và cùng thiết lập train. Dừng ở 3 vòng.
- **Trạng thái:** Hiệu lực

## QĐ-009

**Đề xuất dùng fine-tune có replay làm cách cập nhật model mặc định**

- **Ngày:** 13/12/2026
- **Xuất phát từ:** Kết quả đợt cuối ([báo cáo chi tiết](bao-cao/BAO_CAO_DOT_CUOI.md))
- **Bối cảnh:** M2 vòng 3 đạt mAP50 51,1 trên val 1.000 ảnh (M0 50,0; M1 49,3) và 49,5 trên val 10.000 ảnh (M0 48,8). M2 không vòng nào thấp hơn M0; M1 tụt ở vòng 2.
- **Các phương án đã cân nhắc:**
  1. *Fine-tune chỉ trên dữ liệu mới.* Rẻ hơn về GPU, nhưng có vòng làm model kém đi. Loại.
  2. *Fine-tune có replay 60% cũ + 40% mới.* Tốn GPU khoảng 2,5 lần mỗi vòng (vài phút), không tốn thêm công gán nhãn. **Chọn.**
- **Quyết định:** Đề xuất dùng fine-tune có replay, kết hợp active learning theo điểm yếu kèm hệ số trúng để giám sát.
- **Việc phải làm theo:**
  - [ ] Lặp lại với vài seed để khẳng định mức tăng.
  - [ ] Thử ngân sách lớn hơn 1.000 ảnh mỗi vòng để xem lỗi được nhắm có giảm không.
- **Trạng thái:** Hiệu lực

---

## Mẫu để copy

```markdown
## QĐ-NNN

**Quyết định trong một dòng**

- **Ngày:** dd/mm/yyyy
- **Người tham gia:** @ (chốt), @, @
- **Xuất phát từ:** [P-NNN](VAN_DE.md#p-nnn) | Họp tuần NN | …
- **Bối cảnh:** vì sao phải quyết định
- **Các phương án đã cân nhắc:**
  1. *Phương án* — ưu / nhược. Loại hoặc **Chọn.**
  2. *Phương án* — ưu / nhược. Loại hoặc **Chọn.**
- **Quyết định:** đủ rõ để người không dự họp vẫn làm đúng
- **Việc phải làm theo:**
  - [ ] việc (@người phụ trách)
- **Trạng thái:** Hiệu lực
```

Nhớ thêm một dòng vào bảng **Danh sách** ở đầu file, và đóng mục P-xxx tương ứng trong backlog.
