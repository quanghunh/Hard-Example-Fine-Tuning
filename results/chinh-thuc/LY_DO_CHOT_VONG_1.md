# Lý do chốt điểm yếu M2 · vòng 1 · chạy chính thức · Nhóm chốt

Model hiện tại: **m0**, đo trên test. Bảng xếp hạng đầy đủ ở `PHAN_TICH_VONG_1.md` mục E.

Cách chốt: lấy các điểm yếu có ưu tiên > 0 (đã loại điểm yếu ít lỗi, không vượt mức chung, pool thiếu ảnh, nhắm 2 vòng mà lỗi không giảm, hoặc vòng trước chọn ảnh không trúng mà lỗi không giảm). Nhóm lớp đang tụt recall ≥ 1 điểm so với m0 được nhân ưu tiên × 1,5. Chọn 2 điểm yếu khác nhóm lớp, tối đa 1 điểm yếu vật nhỏ (L3/L4).

## Chốt

1. **L1 Nhận nhầm lớp × xe lớn**
   - 397 lỗi trên test (22.6% số vật nhóm), lỗi vượt mức chung 373 → ảnh hưởng 6.8% tổng lỗi vượt
   - Sửa được 3/3, an toàn 2/3, pool còn 2870 ảnh có nhóm này
   - Ưu tiên 41 (không nhân 1,5) = **41**
   - Lịch sử lỗi (m0 → vòng trước): chưa nhắm vòng nào
2. **L2 Hộp lệch × car**
   - 3878 lỗi trên test (12.8% số vật nhóm), lỗi vượt mức chung 516 → ảnh hưởng 9.4% tổng lỗi vượt
   - Sửa được 2/3, an toàn 2/3, pool còn 9816 ảnh có nhóm này
   - Ưu tiên 38 (không nhân 1,5) = **38**
   - Lịch sử lỗi (m0 → vòng trước): chưa nhắm vòng nào

## Ứng viên bị bỏ

| Điểm yếu | Lỗi | Ưu tiên | Lý do bỏ |
|---|---:|---:|---|
| L4 × pedestrian | 774 | 21 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L5 × pedestrian | 305 | 17 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L5 × xe lớn | 294 | 17 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L3 × traffic sign | 1926 | 16 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L3 × traffic light | 1472 | 12 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L8 × traffic sign | 2661 | 10 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L1 × lớp yếu | 88 | 0 | bị loại: pool thiếu ảnh |
| L5 × lớp yếu | 138 | 0 | bị loại: pool thiếu ảnh |
| L4 × lớp yếu | 116 | 0 | bị loại: pool thiếu ảnh |
| L7 × lớp yếu | 12 | 0 | bị loại: ít lỗi (<30); pool thiếu ảnh |
| L6 × lớp yếu | 14 | 0 | bị loại: ít lỗi (<30); pool thiếu ảnh |

## Nhóm đang tụt so với m0 (recall vật trên test)

- Không nhóm nào tụt ≥ 1 điểm.

## Kỳ vọng vòng sau

- L1 × xe lớn: lỗi đang 397, kỳ vọng giảm rõ, khoảng 5–15%. Phần ảnh điểm yếu nên trúng ≥ ×1,5; nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.
- L2 × car: lỗi đang 3878, kỳ vọng giảm rõ, khoảng 5–15%. Phần ảnh điểm yếu nên trúng ≥ ×1,5; nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.
