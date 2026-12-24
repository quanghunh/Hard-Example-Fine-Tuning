# Nhật ký vòng lặp active learning

### Vòng 1 · random · 19:09 09/12
- Điểm yếu: rider, truck, bus, motorcycle, bicycle
- Thành phần: {'random': 500}
- 500 ảnh chọn có: 9229 vật; xe máy 18, rider 34, xe đạp 60, truck 222, bus 68; ảnh đêm 200, trời xấu 81, ảnh đông 110 · chọn mất 3s
- Train 3500 ảnh, 12 epoch (13 phút): dev mAP50 48.1% (epoch 9)

### Vòng 1 · targeted · 19:28 09/12
- Điểm yếu: rider, truck, bus, motorcycle, bicycle
- Thành phần: {'điểm yếu rider+motorcycle+bicycle': 150, 'điểm yếu truck+bus': 150, 'không chắc chắn': 150, 'random': 50}
- 500 ảnh chọn có: 11221 vật; xe máy 98, rider 165, xe đạp 277, truck 585, bus 260; ảnh đêm 90, trời xấu 84, ảnh đông 178 · chọn mất 369s
- Train 3500 ảnh, 12 epoch (12 phút): dev mAP50 48.4% (epoch 9)

### Vòng 1 · oracle · 19:41 09/12
- Điểm yếu: rider, truck, bus, motorcycle, bicycle
- Thành phần: {'điểm yếu rider+motorcycle+bicycle': 150, 'điểm yếu truck+bus': 150, 'khó (FN+0,5FP, nhãn thật)': 150, 'random': 50}
- 500 ảnh chọn có: 14001 vật; xe máy 134, rider 219, xe đạp 353, truck 730, bus 279; ảnh đêm 80, trời xấu 67, ảnh đông 263 · chọn mất 85s
- Train 3500 ảnh, 12 epoch (12 phút): dev mAP50 48.0% (epoch 9)

### Vòng 2 · random · 20:23 09/12
- Điểm yếu: pedestrian, rider, motorcycle, bicycle
- Thành phần: {'random': 500}
- 500 ảnh chọn có: 9341 vật; xe máy 24, rider 38, xe đạp 36, truck 247, bus 75; ảnh đêm 189, trời xấu 101, ảnh đông 114 · chọn mất 2s
- Train 4000 ảnh, 12 epoch (14 phút): dev mAP50 47.7% (epoch 6)

### Vòng 2 · targeted · 20:42 09/12
- Điểm yếu: pedestrian, rider, motorcycle, bicycle
- Thành phần: {'điểm yếu rider+motorcycle+bicycle': 150, 'điểm yếu pedestrian': 150, 'không chắc chắn': 150, 'random': 50}
- 500 ảnh chọn có: 12940 vật; xe máy 70, rider 170, xe đạp 270, truck 302, bus 146; ảnh đêm 96, trời xấu 77, ảnh đông 236 · chọn mất 310s
- Train 4000 ảnh, 12 epoch (14 phút): dev mAP50 49.8% (epoch 7)

### Vòng 2 · oracle · 21:02 09/12
- Điểm yếu: pedestrian, rider, motorcycle, bicycle
- Thành phần: {'điểm yếu rider+motorcycle+bicycle': 150, 'điểm yếu pedestrian': 150, 'khó (FN+0,5FP, nhãn thật)': 150, 'random': 50}
- 500 ảnh chọn có: 14877 vật; xe máy 121, rider 215, xe đạp 295, truck 314, bus 154; ảnh đêm 107, trời xấu 60, ảnh đông 316 · chọn mất 358s
- Train 4000 ảnh, 12 epoch (14 phút): dev mAP50 49.8% (epoch 9)

### Vòng 3 · random · 21:26 09/12
- Điểm yếu: pedestrian, truck, bus
- Thành phần: {'random': 500}
- 500 ảnh chọn có: 8862 vật; xe máy 23, rider 36, xe đạp 57, truck 206, bus 93; ảnh đêm 228, trời xấu 80, ảnh đông 95 · chọn mất 3s
- Train 4500 ảnh, 12 epoch (16 phút): dev mAP50 47.5% (epoch 8)

### Vòng 3 · targeted · 21:58 09/12
- Điểm yếu: pedestrian, truck, bus
- Thành phần: {'điểm yếu pedestrian': 150, 'điểm yếu truck+bus': 150, 'không chắc chắn': 150, 'random': 50}
- 500 ảnh chọn có: 11875 vật; xe máy 17, rider 44, xe đạp 86, truck 516, bus 219; ảnh đêm 124, trời xấu 91, ảnh đông 203 · chọn mất 300s
- Train 4500 ảnh, 12 epoch (15 phút): dev mAP50 49.6% (epoch 12)

### Vòng 3 · oracle · 22:20 09/12
- Điểm yếu: pedestrian, truck, bus
- Thành phần: {'điểm yếu pedestrian': 150, 'điểm yếu truck+bus': 150, 'khó (FN+0,5FP, nhãn thật)': 150, 'random': 50}
- 500 ảnh chọn có: 13673 vật; xe máy 27, rider 61, xe đạp 133, truck 660, bus 242; ảnh đêm 107, trời xấu 69, ảnh đông 270 · chọn mất 398s
- Train 4500 ảnh, 12 epoch (15 phút): dev mAP50 49.5% (epoch 7)
