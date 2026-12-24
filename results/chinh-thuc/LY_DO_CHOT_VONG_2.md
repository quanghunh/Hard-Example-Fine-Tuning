# Lý do chốt điểm yếu M2 · vòng 2 · chạy chính thức · Nhóm chốt

Model hiện tại: **m2_r1**, đo trên test. Bảng xếp hạng đầy đủ ở `PHAN_TICH_VONG_2.md` mục E.

Cách chốt: lấy các điểm yếu có ưu tiên > 0 (đã loại điểm yếu ít lỗi, không vượt mức chung, pool thiếu ảnh, nhắm 2 vòng mà lỗi không giảm, hoặc vòng trước chọn ảnh không trúng mà lỗi không giảm). Nhóm lớp đang tụt recall ≥ 1 điểm so với m0 được nhân ưu tiên × 1,5. Chọn 2 điểm yếu khác nhóm lớp, tối đa 1 điểm yếu vật nhỏ (L3/L4).

## Chốt

1. **L2 Hộp lệch × car**
   - 4003 lỗi trên test (13.2% số vật nhóm), lỗi vượt mức chung 574 → ảnh hưởng 10.1% tổng lỗi vượt
   - Sửa được 2/3, an toàn 2/3, pool còn 8851 ảnh có nhóm này
   - Ưu tiên 41 (không nhân 1,5) = **41**
   - Lịch sử lỗi (m0 → vòng trước): 3878 → 4003; đã nhắm ở vòng 1
2. **L1 Nhận nhầm lớp × xe lớn**
   - 404 lỗi trên test (23.0% số vật nhóm), lỗi vượt mức chung 380 → ảnh hưởng 6.7% tổng lỗi vượt
   - Sửa được 3/3, an toàn 2/3, pool còn 2450 ảnh có nhóm này
   - Ưu tiên 40 (không nhân 1,5) = **40**
   - Lịch sử lỗi (m0 → vòng trước): 397 → 404; đã nhắm ở vòng 1

## Ứng viên bị bỏ

| Điểm yếu | Lỗi | Ưu tiên | Lý do bỏ |
|---|---:|---:|---|
| L4 × pedestrian | 829 | 36 (×1,5) | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L5 × pedestrian | 322 | 27 (×1,5) | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L3 × traffic sign | 1940 | 16 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L5 × xe lớn | 283 | 15 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L8 × traffic light | 2408 | 13 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L3 × traffic light | 1390 | 11 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L5 × lớp yếu | 140 | 0 | bị loại: pool thiếu ảnh |
| L1 × lớp yếu | 83 | 0 | bị loại: pool thiếu ảnh |
| L4 × lớp yếu | 120 | 0 | bị loại: pool thiếu ảnh |
| L6 × lớp yếu | 16 | 0 | bị loại: ít lỗi (<30); pool thiếu ảnh |
| L7 × lớp yếu | 11 | 0 | bị loại: ít lỗi (<30); pool thiếu ảnh |

## Nhóm đang tụt so với m0 (recall vật trên test)

- pedestrian: 49.2 → 47.5 (-1.7 điểm)

## Kỳ vọng vòng sau

- L2 × car: lỗi đang 4003, kỳ vọng giảm rõ, khoảng 5–15%. Phần ảnh điểm yếu nên trúng ≥ ×1,5; nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.
- L1 × xe lớn: lỗi đang 404, kỳ vọng giảm rõ, khoảng 5–15%. Phần ảnh điểm yếu nên trúng ≥ ×1,5; nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.
- Các nhóm đang tụt (pedestrian) nên không tụt thêm.
