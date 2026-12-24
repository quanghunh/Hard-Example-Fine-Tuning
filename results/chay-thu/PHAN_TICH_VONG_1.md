# Phiếu phân tích trước vòng 1 · M2 · chạy thử

Model hiện tại: **m0**. Mọi số đo trên **test** (300 ảnh, 5547 vật). Val niêm phong, không dùng ở đây.

## A. Model qua các vòng (test)

| Chỉ số | m0 |
|---|---:|
| mAP50 tổng | 40.8 |
| Precision@0,25 | 64.3 |
| Recall@0,25 | 54.5 |
| AP50 nhóm pedestrian | 55.4 |
| AP50 nhóm lớp yếu | 29.0 |
| AP50 nhóm car | 69.0 |
| AP50 nhóm xe lớn | 24.9 |
| AP50 nhóm traffic light | 46.6 |
| AP50 nhóm traffic sign | 47.2 |
| Recall vật nhóm pedestrian | 47.9 |
| Recall vật nhóm lớp yếu | 25.5 |
| Recall vật nhóm car | 64.6 |
| Recall vật nhóm xe lớn | 28.9 |
| Recall vật nhóm traffic light | 44.8 |
| Recall vật nhóm traffic sign | 41.3 |

## E. Xếp hạng điểm yếu (cách mới)

Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < 10 lỗi, không vượt mức chung, hoặc pool có < 2× 30 ảnh cần.

| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | L2 Hộp lệch × car ★ | 480 | 15.8% | 92 | 13.7 | 2 | 2 | 978 |  | 55 |  |
| 2 | L1 Nhận nhầm lớp × xe lớn ★ | 62 | 35.8% | 59 | 8.7 | 3 | 2 | 301 |  | 52 |  |
| 3 | L3 Sót vì rất nhỏ (<16 px) × traffic sign ★ | 274 | 25.5% | 137 | 20.4 | 1 | 1 | 800 |  | 20 |  |
| 4 | L3 Sót vì rất nhỏ (<16 px) × traffic light | 223 | 26.5% | 116 | 17.2 | 1 | 1 | 503 |  | 17 |  |
| 5 | L5 Sót vì bị che / cắt mép × xe lớn | 37 | 21.4% | 29 | 4.3 | 2 | 2 | 301 |  | 17 |  |
| 6 | L4 Sót vì nhỏ (16–32 px) × traffic sign | 202 | 18.8% | 81 | 12.0 | 1 | 1 | 800 |  | 12 |  |
| 7 | L5 Sót vì bị che / cắt mép × pedestrian | 31 | 8.2% | 13 | 2.0 | 2 | 3 | 247 |  | 12 |  |
| 8 | L7 Sót vật rõ (thiếu dữ liệu) × traffic sign | 39 | 3.6% | 26 | 3.9 | 3 | 1 | 800 |  | 12 |  |
| 9 | L4 Sót vì nhỏ (16–32 px) × pedestrian | 68 | 18.1% | 26 | 3.8 | 1 | 3 | 247 |  | 11 |  |
| 10 | L7 Sót vật rõ (thiếu dữ liệu) × pedestrian | 10 | 2.7% | 6 | 0.8 | 3 | 3 | 247 |  | 7 |  |
| 11 | L6 Sót vì điều kiện khó (đêm, trời xấu) × pedestrian | 12 | 3.2% | 8 | 1.2 | 2 | 3 | 86 |  | 7 |  |
| 12 | L8 Báo vật không có × xe lớn | 57 | 32.9% | 21 | 3.1 | 1 | 2 | 301 |  | 6 |  |
| 13 | L5 Sót vì bị che / cắt mép × car | 147 | 4.8% | 5 | 0.8 | 2 | 2 | 978 |  | 3 |  |
| 14 | L6 Sót vì điều kiện khó (đêm, trời xấu) × traffic sign | 21 | 2.0% | 10 | 1.4 | 2 | 1 | 400 |  | 3 |  |

**3 ứng viên (★):** L2 × car; L1 × xe lớn; L3 × traffic sign

Chốt bằng: `M2_WEAK[r] = [("L1", "xe lớn"), ("L7", "lớp yếu")]` rồi chạy ô vòng r.
