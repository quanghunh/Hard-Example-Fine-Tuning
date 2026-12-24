# Lý do chốt điểm yếu M2 · vòng 3 · chạy chính thức · Nhóm chốt

Model hiện tại: **m2_r2**, đo trên test. Bảng xếp hạng đầy đủ ở `PHAN_TICH_VONG_3.md` mục E.

Cách chốt: lấy các điểm yếu có ưu tiên > 0 (đã loại điểm yếu ít lỗi, không vượt mức chung, pool thiếu ảnh, nhắm 2 vòng mà lỗi không giảm, hoặc vòng trước chọn ảnh không trúng mà lỗi không giảm). Nhóm lớp đang tụt recall ≥ 1 điểm so với m0 được nhân ưu tiên × 1,5. Chọn 2 điểm yếu khác nhóm lớp, tối đa 1 điểm yếu vật nhỏ (L3/L4).

## Chốt

1. **L4 Sót vì nhỏ (16–32 px) × pedestrian**
   - 800 lỗi trên test (19.5% số vật nhóm), lỗi vượt mức chung 425 → ảnh hưởng 7.6% tổng lỗi vượt
   - Sửa được 1/3, an toàn 3/3, pool còn 1852 ảnh có nhóm này
   - Ưu tiên 23 (không nhân 1,5) = **23**
   - Lịch sử lỗi (m0 → vòng trước): chưa nhắm vòng nào
   - Lưu ý: vật nhỏ: thêm ảnh ít tác dụng
2. **L5 Sót vì bị che / cắt mép × xe lớn**
   - 270 lỗi trên test (15.4% số vật nhóm), lỗi vượt mức chung 207 → ảnh hưởng 3.7% tổng lỗi vượt
   - Sửa được 2/3, an toàn 2/3, pool còn 2030 ảnh có nhóm này
   - Ưu tiên 15 (không nhân 1,5) = **15**
   - Lịch sử lỗi (m0 → vòng trước): chưa nhắm vòng nào

## Ứng viên bị bỏ

| Điểm yếu | Lỗi | Ưu tiên | Lý do bỏ |
|---|---:|---:|---|
| L5 × pedestrian | 313 | 18 | trùng nhóm lớp với điểm yếu đã chọn |
| L3 × traffic sign | 1908 | 16 | đã có 1 điểm yếu vật nhỏ (L3/L4); vật nhỏ: thêm ảnh ít tác dụng |
| L3 × traffic light | 1482 | 12 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L8 × traffic sign | 2824 | 11 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L8 × traffic light | 2200 | 9 | ưu tiên thấp hơn 2 điểm yếu đã chọn |
| L4 × traffic sign | 1394 | 8 | ưu tiên thấp hơn 2 điểm yếu đã chọn; vật nhỏ: thêm ảnh ít tác dụng |
| L1 × xe lớn | 405 | 0 | bị loại: đã nhắm 2 vòng, lỗi không giảm (397 → 405) |
| L2 × car | 3918 | 0 | bị loại: đã nhắm 2 vòng, lỗi không giảm (3878 → 3918) |
| L5 × lớp yếu | 140 | 0 | bị loại: pool thiếu ảnh |
| L1 × lớp yếu | 85 | 0 | bị loại: pool thiếu ảnh |
| L4 × lớp yếu | 118 | 0 | bị loại: pool thiếu ảnh |
| L7 × lớp yếu | 12 | 0 | bị loại: ít lỗi (<30); pool thiếu ảnh |

## Nhóm đang tụt so với m0 (recall vật trên test)

- lớp yếu: 27.1 → 25.9 (-1.1 điểm)

## Kỳ vọng vòng sau

- L4 × pedestrian: lỗi đang 800, kỳ vọng nhỏ (vật nhỏ khó sửa bằng thêm ảnh). Phần ảnh điểm yếu nên trúng ≥ ×1,5; nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.
- L5 × xe lớn: lỗi đang 270, kỳ vọng giảm rõ, khoảng 5–15%. Phần ảnh điểm yếu nên trúng ≥ ×1,5; nếu không trúng và lỗi không giảm, vòng sau sẽ tự loại.
- Các nhóm đang tụt (lớp yếu) nên không tụt thêm.
