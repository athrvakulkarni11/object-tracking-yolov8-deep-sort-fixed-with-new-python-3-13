# 🎯 Object Tracking — YOLOv8 + Deep SORT

Real-time **multi-object detection and tracking** using [YOLOv8](https://github.com/ultralytics/ultralytics) for object detection and [Deep SORT](https://arxiv.org/abs/1703.07402) for object tracking. Each detected object is assigned a persistent ID that follows it across video frames.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?logo=yolo)](https://docs.ultralytics.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Overview

This project combines two powerful techniques:

| Component | Role | Description |
|-----------|------|-------------|
| **YOLOv8** | Detection | Identifies objects (people, vehicles, etc.) in each frame with bounding boxes |
| **Deep SORT** | Tracking | Assigns and maintains unique IDs for each object across frames using appearance features + Kalman filtering |

### How It Works

```
Video Frame → YOLOv8 Detection → Deep SORT Tracker → Annotated Output
                  ↓                      ↓
           Bounding Boxes         Persistent IDs
           + Confidence           + Re-identification
```

1. **Detection** — YOLOv8 processes each frame and outputs bounding boxes with confidence scores.
2. **Feature Extraction** — A CNN encoder (`mars-small128.pb`) extracts appearance features from each detected object.
3. **Tracking** — Deep SORT associates detections across frames using a combination of:
   - Kalman filter for motion prediction
   - Cosine distance on appearance features for re-identification
4. **Output** — Each tracked object is drawn with a unique color-coded bounding box and its track ID.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/athrvakulkarni11/object-tracking-yolov8-deep-sort-fixed-with-new-python-3-13.git
cd object-tracking-yolov8-deep-sort-fixed-with-new-python-3-13
```

### 2. Set Up Virtual Environment

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Tracker

```bash
python main.py
```

The output video with tracked objects will be saved as **`out.mp4`** in the project root.

> **Note:** The Deep SORT model (`model_data/mars-small128.pb`) and a sample test video (`data/people.mp4`) are already included in this repo — no extra downloads needed.

---

## 📁 Project Structure

```
object-tracking-yolov8-deep-sort/
│
├── main.py                  # Main entry point — runs detection + tracking pipeline
├── tracker.py               # Wrapper around Deep SORT tracker
├── requirements.txt         # Python dependencies
│
├── deep_sort/               # Deep SORT module (cloned separately)
│   ├── deep_sort/
│   │   ├── tracker.py       # Core Deep SORT tracker
│   │   ├── detection.py     # Detection data structure
│   │   ├── kalman_filter.py # Kalman filter for motion prediction
│   │   ├── linear_assignment.py  # Hungarian algorithm matching
│   │   └── nn_matching.py   # Nearest neighbor distance metric
│   └── tools/
│       └── generate_detections.py  # CNN feature encoder
│
├── model_data/              # Pre-trained models
│   └── mars-small128.pb     # Re-ID feature extraction model
│
├── data/                    # Input video files
│   └── people.mp4
│
└── out.mp4                  # Output video (generated after running)
```

---

## ⚙️ Configuration

You can adjust the following parameters in the source code:

### Detection (`main.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `detection_threshold` | `0.5` | Minimum confidence score to consider a detection |
| YOLO model | `yolov8n.pt` | YOLOv8 model variant (`n`, `s`, `m`, `l`, `x`) |

### Tracking (`tracker.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_cosine_distance` | `0.4` | Maximum cosine distance for appearance matching |
| `nn_budget` | `None` | Maximum size of the appearance descriptor gallery |

### Using a Different Video

Update the `video_path` in `main.py`:

```python
video_path = os.path.join('.', 'data', 'your_video.mp4')
```

### Using a Different YOLO Model

For better accuracy (at the cost of speed), switch to a larger model:

```python
model = YOLO("yolov8s.pt")  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
```

---

## 📊 YOLOv8 Model Comparison

| Model | Size | mAP | Speed (CPU) | Speed (GPU) |
|-------|------|-----|-------------|-------------|
| YOLOv8n | 6.3 MB | 37.3 | 80 ms | 1.2 ms |
| YOLOv8s | 22.6 MB | 44.9 | 128 ms | 1.4 ms |
| YOLOv8m | 52.0 MB | 50.2 | 234 ms | 2.0 ms |
| YOLOv8l | 87.7 MB | 52.9 | 375 ms | 2.4 ms |
| YOLOv8x | 136.7 MB | 53.9 | 479 ms | 3.5 ms |

---

## 🛠️ Troubleshooting

<details>
<summary><strong>ModuleNotFoundError: No module named 'deep_sort'</strong></summary>

Make sure you've cloned the Deep SORT module:
```bash
git clone https://github.com/computervisiondeveloper/deep_sort.git
```
</details>

<details>
<summary><strong>PowerShell: "running scripts is disabled on this system"</strong></summary>

Run this command to allow script execution:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
</details>

<details>
<summary><strong>OpenCV FFMPEG tag warning</strong></summary>

The warning `tag 0x5634504d/'MP4V' is not supported` is harmless — OpenCV automatically falls back to a compatible codec. The output video will still be generated correctly.
</details>

---

## 🔗 References

- **YOLOv8** — [Ultralytics Documentation](https://docs.ultralytics.com)
- **Deep SORT** — [Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402)
- **Deep SORT Fork** — [computervisiondeveloper/deep_sort](https://github.com/computervisiondeveloper/deep_sort)
- **MARS Dataset** — Feature extraction model trained on [MARS: A Video Benchmark for Large-Scale Person Re-identification](https://zheng-lab.cecs.anu.edu.au/Project/project_mars.html)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
