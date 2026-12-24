
### Vòng 1 · M2 · 21:08 12/12
- Điểm yếu (người chốt): L2 × car; L1 × xe lớn
- Thành phần: {'điểm yếu L2×car': 30, 'điểm yếu L1×xe lớn': 30, 'bất định': 30, 'ngẫu nhiên': 10}
- Hệ số trúng: L2×car: ×0.7; L1×xe lớn: ×2.9
- 100 ảnh mới có: 2009 vật; lớp yếu 51 (xe máy 1, rider 14, xe đạp 36); truck 71, bus 26, pedestrian 277; ảnh đêm 29, trời xấu 12, ảnh đông 25 · chọn mất 14s
- Fine-tune 100 mới + 150 cũ = 250 ảnh, 12 epoch: test mAP50 37.7% (epoch 9) · tổng 2 phút

### Vòng 1 · M1 · 21:09 12/12
- Điểm yếu (tự động): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 30, 'điểm yếu L2×car': 30, 'bất định': 30, 'ngẫu nhiên': 10}
- Hệ số trúng: L1×xe lớn: ×2.9; L2×car: ×2.1
- 100 ảnh mới có: 2347 vật; lớp yếu 46 (xe máy 0, rider 10, xe đạp 36); truck 86, bus 32, pedestrian 240; ảnh đêm 20, trời xấu 13, ảnh đông 37 · chọn mất 8s
- Fine-tune 100 mới + 0 cũ = 100 ảnh, 12 epoch: test mAP50 37.1% (epoch 10) · tổng 1 phút

### Vòng 2 · M2 · 21:21 12/12
- Điểm yếu (người chốt): L1 × xe lớn; L5 × pedestrian
- Thành phần: {'điểm yếu L1×xe lớn': 30, 'điểm yếu L5×pedestrian': 30, 'bất định': 30, 'ngẫu nhiên': 10}
- Hệ số trúng: L1×xe lớn: ×1.3; L5×pedestrian: ×2.9
- 100 ảnh mới có: 2197 vật; lớp yếu 26 (xe máy 6, rider 9, xe đạp 11); truck 52, bus 23, pedestrian 288; ảnh đêm 21, trời xấu 16, ảnh đông 33 · chọn mất 14s
- Fine-tune 100 mới + 150 cũ = 250 ảnh, 12 epoch: test mAP50 39.9% (epoch 9) · tổng 2 phút

### Vòng 2 · M1 · 21:23 12/12
- Điểm yếu (tự động): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 30, 'điểm yếu L2×car': 30, 'bất định': 30, 'ngẫu nhiên': 10}
- Hệ số trúng: L1×xe lớn: ×1.8; L2×car: ×2.6
- 100 ảnh mới có: 2187 vật; lớp yếu 22 (xe máy 4, rider 6, xe đạp 12); truck 67, bus 21, pedestrian 190; ảnh đêm 28, trời xấu 17, ảnh đông 30 · chọn mất 34s
- Fine-tune 100 mới + 0 cũ = 100 ảnh, 12 epoch: test mAP50 37.2% (epoch 9) · tổng 1 phút

### Vòng 3 · M2 · 21:26 12/12
- Điểm yếu (người chốt): L3 × traffic sign; L4 × pedestrian
- Thành phần: {'điểm yếu L3×traffic sign': 30, 'điểm yếu L4×pedestrian': 30, 'bất định': 30, 'ngẫu nhiên': 10}
- Hệ số trúng: L3×traffic sign: ×1.4; L4×pedestrian: ×3.4
- 100 ảnh mới có: 2000 vật; lớp yếu 27 (xe máy 6, rider 10, xe đạp 11); truck 36, bus 12, pedestrian 193; ảnh đêm 42, trời xấu 29, ảnh đông 27 · chọn mất 11s
- Fine-tune 100 mới + 150 cũ = 250 ảnh, 12 epoch: test mAP50 38.6% (epoch 8) · tổng 1 phút

### Vòng 3 · M1 · 21:28 12/12
- Điểm yếu (tự động): L1 × xe lớn; L2 × car
- Thành phần: {'điểm yếu L1×xe lớn': 30, 'điểm yếu L2×car': 30, 'bất định': 30, 'ngẫu nhiên': 10}
- Hệ số trúng: L1×xe lớn: ×1.5; L2×car: ×1.9
- 100 ảnh mới có: 1974 vật; lớp yếu 17 (xe máy 1, rider 7, xe đạp 9); truck 40, bus 20, pedestrian 115; ảnh đêm 35, trời xấu 18, ảnh đông 20 · chọn mất 29s
- Fine-tune 100 mới + 0 cũ = 100 ảnh, 12 epoch: test mAP50 38.3% (epoch 4) · tổng 1 phút
