import json
import os
from pathlib import Path


DATASET_DIR = "D:\deteksilowvision-uang_v2\data\dataset json"   
OUTPUT_DIR  = "D:\deteksilowvision-uang_v2\data\obj"    # folder hasil konversi

CLASSES = [
    "1k",    # class 0
    "2k",    # class 1
    "5k",    # class 2
    "10k",   # class 3
    "20k",   # class 4
    "50k",   # class 5
    "100k",  # class 6
]
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Simpan file obj.names
names_path = os.path.join(OUTPUT_DIR, "obj.names")
with open(names_path, "w") as f:
    f.write("\n".join(CLASSES))
print(f"obj.names tersimpan: {names_path}")

# Konversi semua file JSON
json_files = list(Path(DATASET_DIR).glob("*.json"))
print(f"\nTotal file JSON ditemukan: {len(json_files)}")

sukses = 0
gagal  = 0

for json_path in json_files:
    try:
        with open(json_path, "r") as f:
            data = json.load(f)

        img_w = data["imageWidth"]
        img_h = data["imageHeight"]
        shapes = data["shapes"]

        yolo_lines = []

        for shape in shapes:
            label      = shape["label"]
            shape_type = shape["shape_type"]

            if label not in CLASSES:
                print(f"  [WARNING] Label '{label}' tidak ada di CLASSES — dilewati ({json_path.name})")
                continue

            class_id = CLASSES.index(label)

            if shape_type == "rectangle":
                points = shape["points"]
                # LabelMe simpan rectangle sebagai 2 titik: [top-left, bottom-right]
                x1 = min(points[0][0], points[1][0])
                y1 = min(points[0][1], points[1][1])
                x2 = max(points[0][0], points[1][0])
                y2 = max(points[0][1], points[1][1])

            elif shape_type == "polygon":
                # Kalau pakai polygon, ambil bounding box-nya
                xs = [p[0] for p in shape["points"]]
                ys = [p[1] for p in shape["points"]]
                x1, y1 = min(xs), min(ys)
                x2, y2 = max(xs), max(ys)

            else:
                print(f"  [SKIP] Shape type '{shape_type}' tidak didukung ({json_path.name})")
                continue

            # Konversi ke format YOLO (nilai 0.0 - 1.0)
            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            width    = (x2 - x1) / img_w
            height   = (y2 - y1) / img_h

            # Clamp nilai supaya tidak melebihi 1.0
            x_center = min(max(x_center, 0), 1)
            y_center = min(max(y_center, 0), 1)
            width    = min(max(width,    0), 1)
            height   = min(max(height,   0), 1)

            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

        # Simpan file .txt hasil konversi
        txt_filename = json_path.stem + ".txt"
        txt_path     = os.path.join(OUTPUT_DIR, txt_filename)

        with open(txt_path, "w") as f:
            f.write("\n".join(yolo_lines))

        sukses += 1

    except Exception as e:
        print(f"  [ERROR] {json_path.name}: {e}")
        gagal += 1

print(f"\n=== SELESAI ===")
print(f"Berhasil dikonversi : {sukses} file")
print(f"Gagal               : {gagal} file")
print(f"Hasil tersimpan di  : {OUTPUT_DIR}")