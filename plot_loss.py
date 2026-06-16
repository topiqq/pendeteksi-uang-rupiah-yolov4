import matplotlib.pyplot as plt
import re

# Sesuaikan dengan nama file log-mu
log_file = "training_log.txt"

iterations = []
avg_losses = []

print("Membaca file log...")
with open(log_file, "r") as f:
    for line in f:
        # Mencari baris yang formatnya seperti: " 1000: 1.234, 1.123 avg loss, ..."
        match = re.search(r'^\s*(\d+):\s+[0-9.]+,\s+([0-9.]+)\s+avg loss', line)
        if match:
            iterations.append(int(match.group(1)))
            avg_losses.append(float(match.group(2)))

if not iterations:
    print("Data tidak ditemukan! Pastikan format file log benar.")
else:
    # Membuat grafik
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, avg_losses, label='Average Loss', color='forestgreen', linewidth=2)
    plt.xlabel('Iterations')
    plt.ylabel('Average Loss')
    plt.title('YOLOv4-tiny Training Loss Graph')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Menampilkan dan menyimpan grafik
    plt.savefig('grafik_training.png')
    print("Grafik berhasil disimpan sebagai 'grafik_training.png'")
    plt.show()