import os
import random
from pathlib import Path

# ======================================
# SESUAIKAN PATH INI
# ======================================
OBJ_DIR    = r"D:\deteksilowvision-uang_v2\data\obj"
OUTPUT_DIR = r"D:\deteksilowvision-uang_v2\data\train_valid_split"  # folder untuk menyimpan train.txt & valid.txt
SPLIT_RATIO = 0.8   # 80% train, 20% valid
# ======================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(42)  # supaya hasilnya konsisten

# Ambil semua file gambar
images = [f for f in os.listdir(OBJ_DIR)
          if f.endswith('.jpg') or f.endswith('.png')]

# Pastikan setiap gambar punya pasangan label .txt
valid_images = []
missing_label = []

for img in images:
    stem     = Path(img).stem
    txt_path = os.path.join(OBJ_DIR, stem + ".txt")
    if os.path.exists(txt_path):
        valid_images.append(img)
    else:
        missing_label.append(img)

if missing_label:
    print(f"[WARNING] {len(missing_label)} gambar tidak punya label:")
    for m in missing_label:
        print(f"  - {m}")

# Shuffle & split
random.shuffle(valid_images)
split_idx   = int(len(valid_images) * SPLIT_RATIO)
train_imgs  = valid_images[:split_idx]
valid_imgs  = valid_images[split_idx:]

# Format path yang dibutuhkan darknet
train_lines = [f"data/obj/{img}" for img in train_imgs]
valid_lines = [f"data/obj/{img}" for img in valid_imgs]

# Simpan
with open(os.path.join(OUTPUT_DIR, "train.txt"), "w") as f:
    f.write("\n".join(train_lines))

with open(os.path.join(OUTPUT_DIR, "valid.txt"), "w") as f:
    f.write("\n".join(valid_lines))

print(f"\n=== SPLIT SELESAI ===")
print(f"Total gambar valid : {len(valid_images)}")
print(f"Train              : {len(train_imgs)} gambar")
print(f"Valid              : {len(valid_imgs)} gambar")
print(f"Tersimpan di       : {OUTPUT_DIR}")