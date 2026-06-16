import cv2
import numpy as np

# Load model
net = cv2.dnn.readNet(
    "backup/yolov4-tiny-rupiah_best.weights",
    "yolov4-tiny-rupiah.cfg"
)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# Load kelas
with open("data/obj.names") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names   = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers()]
colors        = np.random.uniform(0, 255, size=(len(classes), 3))

# iVCam otomatis jadi webcam virtual
# coba 1 dulu, kalau gagal ganti ke 2
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Gagal konek ke iVCam, coba ganti angka 1 ke 2")
    exit()

print("Terhubung!")


while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal baca frame...")
        continue

    h, w = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (320, 320),
                                  swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids, confidences, boxes = [], [], []

    for out in outs:
        for det in out:
            scores     = det[5:]
            class_id   = np.argmax(scores)
            confidence = scores[class_id]

            if confidence >  0.3:
                cx = int(det[0] * w)
                cy = int(det[1] * h)
                bw = int(det[2] * w)
                bh = int(det[3] * h)
                boxes.append([cx - bw//2, cy - bh//2, bw, bh])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            label = f"{classes[class_ids[i]]}: {confidences[i]:.0%}"
            color = colors[class_ids[i]]
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Deteksi Uang Rupiah Low Vision", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()