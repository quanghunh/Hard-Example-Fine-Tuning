# Phiếu phân tích trước vòng 2 · M2 · chạy thử

Model hiện tại: **m2_r1**. Mọi số đo trên **test** (300 ảnh, 5547 vật). Val niêm phong, không dùng ở đây.

## A. Model qua các vòng (test)

| Chỉ số | m0 | m2_r1 |
|---|---:|---:|
| mAP50 tổng | 40.8 | 41.2 |
| Precision@0,25 | 64.3 | 63.4 |
| Recall@0,25 | 54.5 | 55.9 |
| AP50 nhóm pedestrian | 55.4 | 54.0 |
| AP50 nhóm lớp yếu | 29.0 | 28.1 |
| AP50 nhóm car | 69.0 | 69.9 |
| AP50 nhóm xe lớn | 24.9 | 27.4 |
| AP50 nhóm traffic light | 46.6 | 46.8 |
| AP50 nhóm traffic sign | 47.2 | 48.1 |
| Recall vật nhóm pedestrian | 47.9 | 46.8 |
| Recall vật nhóm lớp yếu | 25.5 | 21.3 |
| Recall vật nhóm car | 64.6 | 65.4 |
| Recall vật nhóm xe lớn | 28.9 | 36.4 |
| Recall vật nhóm traffic light | 44.8 | 46.9 |
| Recall vật nhóm traffic sign | 41.3 | 43.9 |

## B. Điểm yếu đã nhắm ở vòng 1 có giảm không

| Điểm yếu | Lỗi trước | Lỗi sau | Thay đổi | Đã nhắm ở vòng |
|---|---:|---:|---:|---|
| L2 Hộp lệch × car | 480 | 489 | +9 (+2%) | 1 |
| L1 Nhận nhầm lớp × xe lớn | 62 | 54 | -8 (-13%) | 1 |

## C. Ảnh chọn ở vòng 1 có trúng không

Hệ số trúng = số lỗi đúng điểm yếu mỗi ảnh (model vòng trước, đếm sau khi mở nhãn) ÷ cùng con số trên test. > 1,5 là trúng; ≈ 1 là không hơn chọn bừa.

| Phần | Ảnh | Lỗi/ảnh (test) | L2×car | L1×xe lớn |
|---|---:|---:|---:|---:|
| điểm yếu L2×car | 30 | 11.5 (12.2) | 1.17 / 1.60 (×0.7) | 0.10 / 0.21 (×0.5) |
| điểm yếu L1×xe lớn | 30 | 12.4 (12.2) | 0.97 / 1.60 (×0.6) | 0.60 / 0.21 (×2.9) |
| bất định | 30 | 19.2 (12.2) | 0.97 / 1.60 (×0.6) | 0.23 / 0.21 (×1.1) |
| ngẫu nhiên | 10 | 12.2 (12.2) | 2.30 / 1.60 (×1.4) | 0.20 / 0.21 (×1.0) |

Ảnh mới vòng 1: 2009 vật · lớp yếu 51 · truck+bus 97 · pedestrian 277 · ảnh đêm 29 · ảnh đông 25.

## D. Tác dụng phụ: 8 loại lỗi trước / sau

| Loại lỗi | Trước | Sau | Thay đổi |
|---|---:|---:|---:|
| L1 Nhận nhầm lớp | 103 | 106 | +3 |
| L2 Hộp lệch | 709 | 721 | +12 |
| L3 Sót vì rất nhỏ (<16 px) | 704 | 665 | -39 |
| L4 Sót vì nhỏ (16–32 px) | 625 | 599 | -26 |
| L5 Sót vì bị che / cắt mép | 259 | 240 | -19 |
| L6 Sót vì điều kiện khó (đêm, trời xấu) | 59 | 54 | -5 |
| L7 Sót vật rõ (thiếu dữ liệu) | 65 | 62 | -3 |
| L8 Báo vật không có | 1149 | 1247 | +98 |

## E. Xếp hạng điểm yếu (cách mới)

Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < 10 lỗi, không vượt mức chung, hoặc pool có < 2× 30 ảnh cần.

| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | L2 Hộp lệch × car ★ | 489 | 16.1% | 95 | 14.4 | 2 | 2 | 880 | 480 → 489 | 58 |  |
| 2 | L1 Nhận nhầm lớp × xe lớn ★ | 54 | 31.2% | 51 | 7.7 | 3 | 2 | 242 | 62 → 54 | 46 |  |
| 3 | L3 Sót vì rất nhỏ (<16 px) × traffic sign ★ | 256 | 23.8% | 127 | 19.4 | 1 | 1 | 725 |  | 19 |  |
| 4 | L3 Sót vì rất nhỏ (<16 px) × traffic light | 209 | 24.8% | 108 | 16.5 | 1 | 1 | 461 |  | 16 |  |
| 5 | L5 Sót vì bị che / cắt mép × xe lớn | 31 | 17.9% | 24 | 3.6 | 2 | 2 | 242 |  | 14 |  |
| 6 | L5 Sót vì bị che / cắt mép × pedestrian | 31 | 8.2% | 15 | 2.2 | 2 | 3 | 201 |  | 13 |  |
| 7 | L4 Sót vì nhỏ (16–32 px) × pedestrian | 67 | 17.8% | 26 | 4.0 | 1 | 3 | 201 |  | 12 |  |
| 8 | L7 Sót vật rõ (thiếu dữ liệu) × pedestrian | 13 | 3.5% | 9 | 1.3 | 3 | 3 | 201 |  | 12 |  |
| 9 | L7 Sót vật rõ (thiếu dữ liệu) × traffic sign | 36 | 3.3% | 24 | 3.7 | 3 | 1 | 725 |  | 11 |  |
| 10 | L4 Sót vì nhỏ (16–32 px) × traffic sign | 181 | 16.8% | 65 | 9.9 | 1 | 1 | 725 |  | 10 |  |
| 11 | L6 Sót vì điều kiện khó (đêm, trời xấu) × pedestrian | 13 | 3.5% | 9 | 1.4 | 2 | 3 | 77 |  | 9 |  |
| 12 | L8 Báo vật không có × xe lớn | 57 | 32.9% | 18 | 2.8 | 1 | 2 | 242 |  | 6 |  |
| 13 | L8 Báo vật không có × traffic light | 222 | 26.4% | 33 | 5.0 | 1 | 1 | 461 |  | 5 |  |
| 14 | L6 Sót vì điều kiện khó (đêm, trời xấu) × traffic sign | 19 | 1.8% | 9 | 1.3 | 2 | 1 | 369 |  | 3 |  |

**3 ứng viên (★):** L2 × car; L1 × xe lớn; L3 × traffic sign

Chốt bằng: `M2_WEAK[r] = [("L1", "xe lớn"), ("L7", "lớp yếu")]` rồi chạy ô vòng r.
