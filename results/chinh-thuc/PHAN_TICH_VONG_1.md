# Phiếu phân tích trước vòng 1 · M2 · chạy chính thức

Model hiện tại: **m0**. Mọi số đo trên **test** (3000 ảnh, 55252 vật). Val niêm phong, không dùng ở đây.

## A. Model qua các vòng (test)

| Chỉ số | m0 |
|---|---:|
| mAP50 tổng | 46.8 |
| Precision@0,25 | 69.0 |
| Recall@0,25 | 63.1 |
| AP50 nhóm pedestrian | 54.6 |
| AP50 nhóm lớp yếu | 26.4 |
| AP50 nhóm car | 76.2 |
| AP50 nhóm xe lớn | 46.7 |
| AP50 nhóm traffic light | 58.3 |
| AP50 nhóm traffic sign | 59.7 |
| Recall vật nhóm pedestrian | 49.2 |
| Recall vật nhóm lớp yếu | 27.1 |
| Recall vật nhóm car | 70.1 |
| Recall vật nhóm xe lớn | 47.3 |
| Recall vật nhóm traffic light | 59.0 |
| Recall vật nhóm traffic sign | 56.2 |

## E. Xếp hạng điểm yếu (cách mới)

Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < 30 lỗi, không vượt mức chung, pool có < 2× 300 ảnh cần, đã nhắm ≥ 2 vòng mà lỗi không giảm ≥ 5%, hoặc vòng trước chọn không trúng (< ×1,5) và lỗi không giảm.

| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | L1 Nhận nhầm lớp × xe lớn ★ | 397 | 22.6% | 373 | 6.8 | 3 | 2 | 2870 |  | 41 |  |
| 2 | L2 Hộp lệch × car ★ | 3878 | 12.8% | 516 | 9.4 | 2 | 2 | 9816 |  | 38 |  |
| 3 | L4 Sót vì nhỏ (16–32 px) × pedestrian ★ | 774 | 18.9% | 388 | 7.1 | 1 | 3 | 2611 |  | 21 | vật nhỏ: thêm ảnh ít tác dụng |
| 4 | L5 Sót vì bị che / cắt mép × pedestrian | 305 | 7.4% | 153 | 2.8 | 2 | 3 | 2611 |  | 17 |  |
| 5 | L5 Sót vì bị che / cắt mép × xe lớn | 294 | 16.8% | 229 | 4.2 | 2 | 2 | 2870 |  | 17 |  |
| 6 | L3 Sót vì rất nhỏ (<16 px) × traffic sign | 1926 | 18.5% | 874 | 15.9 | 1 | 1 | 8285 |  | 16 | vật nhỏ: thêm ảnh ít tác dụng |
| 7 | L3 Sót vì rất nhỏ (<16 px) × traffic light | 1472 | 18.2% | 658 | 12.0 | 1 | 1 | 5658 |  | 12 | vật nhỏ: thêm ảnh ít tác dụng |
| 8 | L8 Báo vật không có × traffic sign | 2661 | 25.5% | 564 | 10.3 | 1 | 1 | 8285 |  | 10 |  |
| 9 | L8 Báo vật không có × traffic light | 2165 | 26.8% | 543 | 9.9 | 1 | 1 | 5658 |  | 10 |  |
| 10 | L4 Sót vì nhỏ (16–32 px) × traffic sign | 1423 | 13.7% | 442 | 8.0 | 1 | 1 | 8285 |  | 8 | vật nhỏ: thêm ảnh ít tác dụng |
| 11 | L6 Sót vì điều kiện khó (đêm, trời xấu) × pedestrian | 96 | 2.3% | 66 | 1.2 | 2 | 3 | 914 |  | 7 |  |
| 12 | L2 Hộp lệch × traffic light | 1091 | 13.5% | 196 | 3.6 | 2 | 1 | 5658 |  | 7 |  |
| 13 | L7 Sót vật rõ (thiếu dữ liệu) × traffic sign | 139 | 1.3% | 89 | 1.6 | 3 | 1 | 8285 |  | 5 |  |
| 14 | L7 Sót vật rõ (thiếu dữ liệu) × pedestrian | 42 | 1.0% | 22 | 0.4 | 3 | 3 | 2611 |  | 4 |  |

**3 ứng viên (★):** L1 × xe lớn; L2 × car; L4 × pedestrian

## F. Đề xuất chốt

**Nhóm đề xuất:** L1 × xe lớn; L2 × car (lý do: `LY_DO_CHOT_VONG_1.md`).

Chạy theo đề xuất: `python src/cli.py chay --round 1 --tu-chot`. Chốt khác: `python src/cli.py chay --round 1 --m2 "L1:xe lớn" "L2:car"`.
