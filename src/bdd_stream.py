"""Đọc file nhãn BDD100K (bdd100k_labels_images_*.json hoặc det_*.json) theo TỪNG PHẦN,
không nạp cả file 1,45 GB vào RAM. Dùng chung cho khảo sát (Bước 1) và chuyển nhãn (Bước 4)."""
import json, math

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle", "traffic light", "traffic sign"]
ALIAS = {"person": "pedestrian", "pedestrian": "pedestrian", "rider": "rider", "car": "car",
         "truck": "truck", "bus": "bus", "train": "train", "motor": "motorcycle",
         "motorcycle": "motorcycle", "bike": "bicycle", "bicycle": "bicycle",
         "traffic light": "traffic light", "traffic sign": "traffic sign"}
W, H = 1280, 720


def iter_frames(path, chunk=1 << 24):
    """Trả về lần lượt từng ảnh (dict) trong mảng JSON lớn."""
    dec = json.JSONDecoder()
    buf, pos, started = "", 0, False
    with open(path, encoding="utf-8") as f:
        while True:
            data = f.read(chunk)
            buf = buf[pos:] + data
            pos = 0
            if not started:
                i = buf.find("[")
                if i < 0:
                    if not data:
                        return
                    continue
                pos, started = i + 1, True
            while True:
                while pos < len(buf) and buf[pos] in " \r\n\t,":
                    pos += 1
                if pos >= len(buf) or buf[pos] == "]":
                    break
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break  # object chưa đọc hết, đọc thêm
                yield obj
                pos = end
            if not data:
                return


def boxes_of(frame):
    """-> list[(class_id, x1, y1, x2, y2, occluded, truncated)] chỉ gồm 10 lớp detection."""
    out = []
    for o in frame.get("labels") or []:
        c = ALIAS.get(str(o.get("category", "")).lower())
        b = o.get("box2d")
        if c is None or not b:
            continue
        x1, x2 = sorted((max(0.0, min(W, b["x1"])), max(0.0, min(W, b["x2"]))))
        y1, y2 = sorted((max(0.0, min(H, b["y1"])), max(0.0, min(H, b["y2"]))))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        a = o.get("attributes") or {}
        out.append((CLASSES.index(c), x1, y1, x2, y2, bool(a.get("occluded")), bool(a.get("truncated"))))
    return out


def size_px(b):
    return math.sqrt((b[3] - b[1]) * (b[4] - b[2]))
