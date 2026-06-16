import os
from pathlib import Path

OUTPUT_DIR = "D:\deteksilowvision-uang_v2\data\obj"   # sesuaikan
CLASSES    = ["1k","2k","5k","10k","20k","50k","100k"]

txt_files = list(Path(OUTPUT_DIR).glob("*.txt"))
# Exclude obj.names dari pengecekan
txt_files = [f for f in txt_files if f.name != "obj.names"]

print(f"Total file label : {len(txt_files)}\n")

# Hitung distribusi per kelas
from collections import Counter
class_count = Counter()

for txt_path in txt_files:
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if line:
                class_id = int(line.split()[0])
                class_count[class_id] += 1

print("Distribusi label per kelas:")
print("-" * 30)
for class_id, name in enumerate(CLASSES):
    count = class_count.get(class_id, 0)
    print(f"  {name:8s} (id={class_id}) : {count} objek")