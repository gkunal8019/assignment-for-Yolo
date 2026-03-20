# 🦺 PPE Detection using YOLOv8

A **Personal Protective Equipment (PPE) Detection** system built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), trained to detect safety gear compliance on construction sites and industrial environments.

---

## 📌 Overview

This project fine-tunes a **YOLOv8n** (nano) model on a custom PPE dataset sourced from Roboflow. The model detects whether workers are wearing required safety equipment including helmets, vests, gloves, and boots — and flags violations like missing helmets or missing vests in real-time.

---

## 🗂️ Dataset

| Property        | Details                            |
|-----------------|------------------------------------|
| Source          | Roboflow (`raydensol/skripsi-biqf2`) |
| Train Images    | 6,468                              |
| Validation Images | 560                              |
| Input Size      | 640 × 640                          |
| Format          | YOLOv8                             |

---

## 🏷️ Detection Classes (38 Classes)

| ID | Class           | ID | Class             |
|----|-----------------|----|--------------------|
| 0–3 | *(unlabeled)*  | 24 | helmet             |
| 4  | *(class 4)*     | 25 | helmet on          |
| 5  | Glass           | 26 | ladder             |
| 6  | Gloves          | 27 | mask               |
| 7  | Helmet          | 28 | no boots           |
| 8  | No-Helmet       | 29 | no glove           |
| 9  | Person          | 30 | no helmet          |
| 10 | Reflective-Vest | 31 | no vest            |
| 11 | Safety-Boot     | 32 | paper              |
| 12 | Safety-Vest     | 33 | person             |
| 13 | Vest            | 34 | protectivesuit     |
| 14 | Yelek           | 35 | safety vest        |
| 15 | boots           | 36 | surgical-gloves    |
| 22 | gloves          | 37 | vest               |

---

## 🧠 Model Architecture

| Property         | Value                     |
|------------------|---------------------------|
| Base Model       | YOLOv8n (nano)            |
| Total Layers     | 168 (fused: 72)           |
| Parameters       | 3,013,058                 |
| GFLOPs           | 8.1                       |
| Training Epochs  | 50                        |
| Optimizer        | AdamW (lr=0.000238)       |
| GPU (Training)   | NVIDIA H100 80GB HBM3     |
| GPU (Inference)  | NVIDIA RTX PRO 6000 Blackwell |

---

## 📊 Training Results (Best Checkpoint)

| Metric         | Value  |
|----------------|--------|
| mAP@50         | 0.446  |
| mAP@50-95      | 0.330  |
| Precision      | 0.411  |
| Recall         | 0.625  |
| Training Time  | ~0.285 hours (50 epochs) |

---

## 🖼️ Prediction Sample

> Detection on a group of construction workers — helmets, helmet-on, no-helmet, vest, and person classes identified.

<img width="330" height="330" alt="image" src="https://github.com/user-attachments/assets/d5321a9a-264c-478d-abfa-3d747b092532" />

# Helmate Only

<img width="330" height="330" alt="image" src="https://github.com/user-attachments/assets/74f85e76-2446-4683-9c3b-f00629884ace" />



---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install ultralytics roboflow opencv-python
```

### 2. Run Prediction (CLI)
```bash
!yolo task=detect mode=predict \
  model=/content/best-good-accuracy.pt \
  conf=0.50 iou=0.01 \
  source=/content/images/person.jpg \
  line_width=1 \
  save=True
```

### 3. Run Prediction (Python) with Reduced Font Size
```python
import os, cv2, numpy as np
from ultralytics import YOLO
from google.colab.patches import cv2_imshow

model = YOLO('/content/best-good-accuracy.pt')

results = model.predict(
    source='/content/images/person.jpg',
    conf=0.50,
    iou=0.01
)

annotated_img = results[0].plot(font_size=10, line_width=1, pil=True)
annotated_img = cv2.cvtColor(np.array(annotated_img), cv2.COLOR_RGB2BGR)

os.makedirs('/content/runs/detect/predict_custom', exist_ok=True)
cv2.imwrite('/content/runs/detect/predict_custom/result.jpg', annotated_img)
cv2_imshow(annotated_img)
```

### 4. Filter Helmet Detections Only
```python
helmet_ids = [k for k, v in model.names.items() if "helmet" in v.lower()]
mask = [cls.item() in helmet_ids for cls in results[0].boxes.cls]
results[0].boxes = results[0].boxes[mask]
annotated_img = results[0].plot(font_size=10, line_width=1, pil=True)
```

---

## 📁 Project Structure

```
📦 PPE-Detection
├── 📓 Assignment.ipynb          # Main training & inference notebook
├── 📂 SKRIPSI-2/                # Dataset (Roboflow YOLOv8 format)
│   ├── train/images/
│   ├── train/labels/
│   ├── valid/images/
│   └── data.yaml
├── 📂 runs/detect/
│   ├── train/weights/
│   │   ├── best.pt              # Best model checkpoint
│   │   └── last.pt
│   └── predict_custom/          # Prediction outputs
└── README.md
```

---

## ⚙️ Training Configuration

```bash
!yolo task=detect mode=train \
  model=yolov8n.pt \
  data=/content/SKRIPSI-2/data.yaml \
  epochs=50 \
  imgsz=640 \
  plots=True
```

---

## 📝 Notes

- Use `pil=True` in `.plot()` to enable `font_size` parameter
- `iou=0.01` (very low) used to reduce duplicate box suppression
- Model trained with mixed detect+segment dataset (segments ignored automatically)

---

## 🔗 References

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com)
- [Roboflow Dataset](https://roboflow.com)
