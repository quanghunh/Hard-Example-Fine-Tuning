# Phiếu phân tích trước vòng 3 · M2 · chạy chính thức

Model hiện tại: **m2_r2**. Mọi số đo trên **test** (3000 ảnh, 55252 vật). Val niêm phong, không dùng ở đây.

## A. Model qua các vòng (test)

| Chỉ số | m0 | m2_r1 | m2_r2 |
|---|---:|---:|---:|
| mAP50 tổng | 46.8 | 47.2 | 47.0 |
| Precision@0,25 | 69.0 | 68.7 | 68.5 |
| Recall@0,25 | 63.1 | 63.6 | 63.6 |
| AP50 nhóm pedestrian | 54.6 | 55.0 | 55.4 |
| AP50 nhóm lớp yếu | 26.4 | 26.3 | 26.1 |
| AP50 nhóm car | 76.2 | 76.5 | 76.5 |
| AP50 nhóm xe lớn | 46.7 | 47.8 | 47.1 |
| AP50 nhóm traffic light | 58.3 | 58.8 | 58.4 |
| AP50 nhóm traffic sign | 59.7 | 60.1 | 60.2 |
| Recall vật nhóm pedestrian | 49.2 | 47.5 | 48.2 |
| Recall vật nhóm lớp yếu | 27.1 | 26.3 | 25.9 |
| Recall vật nhóm car | 70.1 | 70.8 | 70.8 |
| Recall vật nhóm xe lớn | 47.3 | 47.4 | 48.1 |
| Recall vật nhóm traffic light | 59.0 | 60.4 | 59.3 |
| Recall vật nhóm traffic sign | 56.2 | 56.3 | 57.0 |

## B. Điểm yếu đã nhắm ở vòng 2 có giảm không

| Điểm yếu | Lỗi trước | Lỗi sau | Thay đổi | Đã nhắm ở vòng |
|---|---:|---:|---:|---|
| L2 Hộp lệch × car | 4003 | 3918 | -85 (-2%) | 1, 2 |
| L1 Nhận nhầm lớp × xe lớn | 404 | 405 | +1 (+0%) | 1, 2 |

## C. Ảnh chọn ở vòng 2 có trúng không

Hệ số trúng = số lỗi đúng điểm yếu mỗi ảnh (model vòng trước, đếm sau khi mở nhãn) ÷ cùng con số trên test. > 1,5 là trúng; ≈ 1 là không hơn chọn bừa.

| Phần | Ảnh | Lỗi/ảnh (test) | L2×car | L1×xe lớn |
|---|---:|---:|---:|---:|
| điểm yếu L2×car | 300 | 14.7 (10.5) | 2.92 / 1.33 (×2.2) | 0.17 / 0.13 (×1.2) |
| điểm yếu L1×xe lớn | 300 | 11.2 (10.5) | 1.15 / 1.33 (×0.9) | 0.26 / 0.13 (×2.0) |
| bất định | 300 | 14.7 (10.5) | 1.18 / 1.33 (×0.9) | 0.19 / 0.13 (×1.4) |
| ngẫu nhiên | 100 | 8.6 (10.5) | 1.34 / 1.33 (×1.0) | 0.14 / 0.13 (×1.0) |

Ảnh mới vòng 2: 22352 vật · lớp yếu 316 · truck+bus 846 · pedestrian 2119 · ảnh đêm 257 · ảnh đông 342.

## D. Tác dụng phụ: 8 loại lỗi trước / sau

| Loại lỗi | Trước | Sau | Thay đổi |
|---|---:|---:|---:|
| L1 Nhận nhầm lớp | 768 | 750 | -18 |
| L2 Hộp lệch | 6254 | 6166 | -88 |
| L3 Sót vì rất nhỏ (<16 px) | 5405 | 5495 | +90 |
| L4 Sót vì nhỏ (16–32 px) | 5038 | 5049 | +11 |
| L5 Sót vì bị che / cắt mép | 2011 | 1982 | -29 |
| L6 Sót vì điều kiện khó (đêm, trời xấu) | 371 | 367 | -4 |
| L7 Sót vật rõ (thiếu dữ liệu) | 280 | 275 | -5 |
| L8 Báo vật không có | 11408 | 11616 | +208 |

## E. Xếp hạng điểm yếu (cách mới)

Ưu tiên = Ảnh hưởng (% lỗi vượt) × Sửa được × An toàn. Bị loại nếu < 30 lỗi, không vượt mức chung, pool có < 2× 300 ảnh cần, đã nhắm ≥ 2 vòng mà lỗi không giảm ≥ 5%, hoặc vòng trước chọn không trúng (< ×1,5) và lỗi không giảm.

| # | Điểm yếu | Số lỗi | Tỉ lệ nhóm | Lỗi vượt | Ảnh hưởng % | Sửa được | An toàn | Ảnh pool | Lịch sử (lỗi qua các vòng) | Ưu tiên | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | L4 Sót vì nhỏ (16–32 px) × pedestrian ★ | 800 | 19.5% | 425 | 7.6 | 1 | 3 | 1852 |  | 23 | vật nhỏ: thêm ảnh ít tác dụng |
| 2 | L5 Sót vì bị che / cắt mép × pedestrian ★ | 313 | 7.6% | 166 | 3.0 | 2 | 3 | 1852 |  | 18 |  |
| 3 | L3 Sót vì rất nhỏ (<16 px) × traffic sign ★ | 1908 | 18.3% | 871 | 15.6 | 1 | 1 | 6651 |  | 16 | vật nhỏ: thêm ảnh ít tác dụng |
| 4 | L5 Sót vì bị che / cắt mép × xe lớn | 270 | 15.4% | 207 | 3.7 | 2 | 2 | 2030 |  | 15 |  |
| 5 | L3 Sót vì rất nhỏ (<16 px) × traffic light | 1482 | 18.4% | 680 | 12.2 | 1 | 1 | 4358 |  | 12 | vật nhỏ: thêm ảnh ít tác dụng |
| 6 | L8 Báo vật không có × traffic sign | 2824 | 27.1% | 633 | 11.3 | 1 | 1 | 6651 |  | 11 |  |
| 7 | L8 Báo vật không có × traffic light | 2200 | 27.3% | 504 | 9.0 | 1 | 1 | 4358 |  | 9 |  |
| 8 | L4 Sót vì nhỏ (16–32 px) × traffic sign | 1394 | 13.4% | 442 | 7.9 | 1 | 1 | 6651 |  | 8 | vật nhỏ: thêm ảnh ít tác dụng |
| 9 | L6 Sót vì điều kiện khó (đêm, trời xấu) × pedestrian | 92 | 2.2% | 65 | 1.2 | 2 | 3 | 672 |  | 7 |  |
| 10 | L2 Hộp lệch × traffic light | 1093 | 13.6% | 193 | 3.5 | 2 | 1 | 4358 |  | 7 |  |
| 11 | L7 Sót vật rõ (thiếu dữ liệu) × pedestrian | 53 | 1.3% | 33 | 0.6 | 3 | 3 | 1852 |  | 5 |  |
| 12 | L7 Sót vật rõ (thiếu dữ liệu) × traffic sign | 143 | 1.4% | 91 | 1.6 | 3 | 1 | 6651 |  | 5 |  |
| 13 | L6 Sót vì điều kiện khó (đêm, trời xấu) × traffic sign | 131 | 1.3% | 62 | 1.1 | 2 | 1 | 3508 |  | 2 |  |
| 14 | L8 Báo vật không có × xe lớn | 384 | 21.9% | 15 | 0.3 | 1 | 2 | 2030 |  | 1 |  |

**3 ứng viên (★):** L4 × pedestrian; L5 × pedestrian; L3 × traffic sign

## F. Đề xuất chốt

**Nhóm đề xuất:** L4 × pedestrian; L5 × xe lớn (lý do: `LY_DO_CHOT_VONG_3.md`).

Chạy theo đề xuất: `python src/cli.py chay --round 3 --tu-chot`. Chốt khác: `python src/cli.py chay --round 3 --m2 "L4:pedestrian" "L5:xe lớn"`.
