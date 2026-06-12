# 🚦 AI Traffic Detection & Emergency Vehicle Priority System

> Real-time CCTV-based traffic monitoring with intelligent emergency vehicle routing for urban intersections.

**Developer:** Soumya Nanda
**Institution:** KIIT University
**Program:** B.Tech Computer Science & Engineering

---

## 📌 Project Description

This project implements an AI-powered traffic monitoring and emergency vehicle priority system designed for urban road networks. Using live or recorded CCTV footage from multiple intersections, the system detects vehicles, computes congestion scores in real time, identifies emergency vehicles (ambulances, police cars), and automatically computes the optimal route to the nearest hospital — avoiding congested intersections.

The system is demonstrated on **Boring Road, Patna** with 6 simulated CCTV camera intersections and 6 nearby hospitals.

**Core capabilities:**
- Multi-class vehicle detection (car, bus, bicycle, motorbike, person, emergency vehicle)
- Per-intersection congestion scoring on a 0.0–1.0 scale
- Automatic emergency vehicle detection with priority routing
- Nearest hospital identification using real road distances (OSRM)
- Interactive live map with color-coded congestion and highlighted emergency route
- Web-based demo UI built with Gradio, deployed on Hugging Face Spaces

---

## 🏗️ Architecture Overview

```
6 CCTV Images (one per intersection)
            │
            ▼
┌───────────────────────────────────┐
│         Two-Model Detection       │
│                                   │
│  Model 1: YOLOv8n (COCO)         │
│  → Detects: car, bus, bicycle,   │
│    motorbike, person              │
│  → Used for: congestion scoring   │
│                                   │
│  Model 2: YOLOv8n (Custom v2)    │
│  → Detects: emergency_vehicle     │
│  → Confidence threshold: 0.55    │
│  → Used for: emergency detection  │
└───────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────┐
│       Congestion Scoring          │
│                                   │
│  Weighted vehicle count / 30      │
│  car=1.0, bus=3.0, bike=0.5,     │
│  moto=0.5, person=0.3            │
│                                   │
│  Score → Level:                   │
│  0.00–0.25 = Low   (green)       │
│  0.25–0.50 = Medium (orange)     │
│  0.50–0.75 = High  (red)         │
│  0.75–1.00 = Critical (darkred)  │
└───────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────┐
│     Emergency Routing (OSRM)      │
│                                   │
│  If emergency detected:           │
│  1. Haversine pre-sort hospitals  │
│  2. OSRM road distance top 3      │
│  3. Select nearest by road        │
│  4. Route avoids high/critical    │
│     congestion intersections      │
└───────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────┐
│      Gradio Web Interface         │
│                                   │
│  - 6 camera image inputs          │
│  - Annotated detection grid       │
│  - Folium map (iframe rendered)   │
│  - ETA + distance to hospital     │
│  - Analysis summary textbox       │
└───────────────────────────────────┘
```

---

## 🤖 AI Tools & Models Used

| Tool | Purpose |
|---|---|
| **YOLOv8n (Ultralytics)** | Object detection backbone |
| **COCO pretrained YOLOv8n** | Street vehicle detection (car, bus, bike, person) |
| **Custom YOLOv8n (v2)** | Emergency vehicle detection, fine-tuned on ambulance dataset |
| **Roboflow** | Dataset sourcing and annotation (ambulance dataset) |
| **OSRM API** | Real road routing and distance calculation |
| **Folium** | Interactive map rendering |
| **Gradio** | Web UI and demo interface |
| **Google Colab** | Training environment (T4 GPU) |
| **Hugging Face Spaces** | Deployment platform |

---

## 📦 Dependencies

```
ultralytics==8.4.56
gradio>=4.0.0
folium
requests
torch
torchvision
numpy
Pillow
```

**System packages:**
```
libgl1
libglib2.0-0
```

Install all Python dependencies:
```bash
pip install ultralytics==8.4.56 gradio folium requests numpy Pillow
```

---

## 🗂️ Dataset

Two datasets were merged to create the final training dataset:

**Street Dataset**
- Format: YOLO
- Classes: bicycle, bus, car, motorbike, person
- Source: CCTV-style traffic footage

**Ambulance Dataset (Roboflow)**
- Source: [ambulance-detection-u4ao4 v4](https://universe.roboflow.com/ambulancedetection/ambulance-detection-u4ao4/dataset/4)
- License: CC BY 4.0
- Classes: AMBULANCE → remapped to `emergency_vehicle` (class 0)
- Train: 1782 images | Valid: 168 | Test: 86

**Final Merged Dataset (final_dataset_v2)**

| Split | Images | Labels |
|---|---|---|
| Train | 1839 | 1839 |
| Valid | 709 | 709 |
| Test | 356 | 356 |

**Final class mapping:**
```
0: emergency_vehicle
1: bicycle
2: bus
3: car
4: motorbike
5: person
```

---

## ⚙️ Setup Instructions

### Option 1 — Run on Google Colab (recommended)

1. Open Google Colab and enable T4 GPU:
   `Runtime → Change runtime type → T4 GPU`

2. Mount Google Drive and restore dataset:
```python
from google.colab import drive
import shutil, os
drive.mount('/content/drive')
shutil.copytree("/content/drive/MyDrive/final_dataset_v2",
                "/content/final_dataset_v2")
```

3. Install ultralytics (version-specific due to PyTorch 2.6 compatibility):
```python
import subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","ultralytics==8.4.56","-q"])
```

4. Apply PyTorch 2.6 safe globals fix:
```python
import torch, ultralytics.nn.tasks
torch.serialization.add_safe_globals([
    ultralytics.nn.tasks.DetectionModel
])
```

5. Run the Gradio app cell and open the generated `share=True` link.

### Option 2 — Hugging Face Spaces (live demo)

The app is deployed at:
```
https://huggingface.co/spaces/[username]/traffic-detection-patna
```

Upload these files to your Space:
- `app.py`
- `requirements.txt`
- `packages.txt`
- `v2_best.pt` (trained model weights)

---

## 🏋️ Model Training

The custom emergency vehicle model was trained using:

```python
model = YOLO("yolov8n.pt")
model.train(
    data      = "final_dataset_v2/data.yaml",
    epochs    = 40,
    imgsz     = 416,
    batch     = 32,
    optimizer = "AdamW",
    lr0       = 0.001,
    cos_lr    = True,
    amp       = True,
    cls       = 2.0,       # boosted classification loss for rare class
    mosaic    = 1.0,
    hsv_v     = 0.5,       # brightness augmentation for lighting variation
    fliplr    = 0.5,
)
```

**Why two models instead of one?**
The emergency vehicle training data (clean ambulance photos) had a domain gap with real CCTV footage. Using the COCO-pretrained model for street vehicles and the custom model only for emergency detection solved false positive and missed detection issues.

---

## 🗺️ Routing System

**Intersections monitored (Boring Road, Patna):**

| Camera | Intersection | Coordinates |
|---|---|---|
| CAM 1 | Patna Women's College Crossing | 25.6173, 85.1142 |
| CAM 2 | Boring Road Square | 25.6165, 85.1135 |
| CAM 3 | SK Puri Crossing | 25.6155, 85.1128 |
| CAM 4 | Nageshwar Colony Crossing | 25.6145, 85.1120 |
| CAM 5 | Rajendra Nagar Crossing | 25.6135, 85.1112 |
| CAM 6 | AN College / Pani Tanki | 25.6125, 85.1105 |

**Hospitals in routing system:**
Jyoti Punj Hospital, Paras HMRI Hospital, Ruban Memorial Hospital, Patna Medical College, Medanta Hospital Patna, Big Apollo Spectra Hospital

**Routing logic:**
1. Nearest hospital pre-ranked by Haversine (straight-line) distance
2. Top 3 verified by OSRM real road distance
3. Route computed avoiding High/Critical congestion intersections
4. ETA and distance displayed on map

---

## 📁 Project Structure

```
traffic-detection-patna/
├── app.py                  # Main Gradio application
├── requirements.txt        # Python dependencies
├── packages.txt            # System dependencies
├── v2_best.pt              # Trained YOLOv8 model weights
├── README.md               # This file
└── final_dataset_v2/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Model | YOLOv8n |
| Training epochs | 40 |
| Image size | 416×416 |
| Emergency vehicle conf threshold | 0.55 |
| Street vehicle conf threshold | 0.25 (adjustable) |
| Congestion levels | 4 (Low / Medium / High / Critical) |
| Hospitals in routing system | 6 |
| Intersections monitored | 6 |

---

## ⚠️ Known Limitations

- Emergency vehicle detection depends on visual similarity to training data; highly occluded or distant ambulances may be missed
- OSRM routing requires internet connectivity
- Congestion scores are based on vehicle count weights, not actual speed or density sensors
- System currently processes static images; real-time video stream integration is future work

---

## 🔮 Future Work

- Real-time video stream support from live CCTV feeds
- Integration with traffic signal control systems for green corridor automation
- Grad-CAM explainability visualization
- Expanded dataset with more diverse ambulance/emergency vehicle types
- Mobile alert system for nearby drivers

---

## 👤 Developer

**Soumya Nanda**
B.Tech Computer Science & Engineering
KIIT University

---

## 📄 License

This project is for academic purposes.
Ambulance dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
