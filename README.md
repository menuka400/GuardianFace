# GuardianFace

**Real-time face recognition with guided multi-angle registration, multi-face tracking and gender estimation, running fully locally in Python.**

You register once by looking straight and then turning your head left and right. GuardianFace records samples from many angles, then recognizes you live on camera. It handles several faces in the same frame, and people who are not registered are labeled **Unknown**.

---

## Demo

> The video is hosted on YouTube because it is too large for GitHub. Click the thumbnail to watch.
> If the thumbnail is blank, YouTube is still processing the upload. Use the link below it.

[![GuardianFace demo video](https://img.youtube.com/vi/92jSc4CMgZU/maxresdefault.jpg)](https://youtu.be/92jSc4CMgZU)

**Watch on YouTube:** https://youtu.be/92jSc4CMgZU

The demo shows guided registration (sped up 2x), then live recognition. Only one user is registered, so the faces on the phone are correctly shown as **Unknown**.

![Recognition screenshot](assets/recognition_demo.jpg)

*Live recognition. The registered user is green (Menuka, Male, match 0.81). The face on the phone is orange (Unknown, Female 73%, match 0.10), with a countdown to offer registration.*

---

## Features

- **Guided registration.** On-screen instructions, a live head-angle (yaw) gauge and voice prompts walk you through front, left and right poses.
- **Multi-angle sampling.** Each side is split into 10 angle zones, and each zone has its own sample target. The system learns your face from near-frontal to far-side views.
- **Real-time recognition.** Each face is matched against every stored sample, using a short window of frames to avoid flicker.
- **Multi-face support.** Up to 6 faces per frame, each tracked and recognized independently. One name can belong to only one face at a time.
- **Unknown handling.** Faces that don't match anyone are labeled Unknown. If an unknown face stays in view for 10 seconds, the app offers registration.
- **Gender estimation.** A small neural network predicts gender for every face from its ArcFace embedding.
- **Voice feedback.** Pre-recorded MP3 clips play for greetings and registration guidance.
- **Local only.** No cloud, no external API. Face data stays in a local SQLite database.

---

## How it works

![System workflow](assets/system_workflow.jpg)

1. **Webcam** captures 640 × 480 frames (mirrored).
2. **YOLOv11 face detector** finds faces (confidence 0.5).
3. Each face is **cropped and resized to 112 × 112** (BGR).
4. **ArcFace (InsightFace Buffalo_L)** turns the crop into a **512-dimension, L2-normalized embedding**.
5. The embedding goes to two places:
   - **Identity matching** (gold path): cosine similarity against all stored samples of every user, averaged over a 5-frame window.
   - **Gender MLP** (green path): predicts Male or Female.
6. A face is **recognized** if its score is above `0.45` and ahead of the second-best user by at least `0.05`. A recognized user gets a voice greeting.
7. If a face stays **unknown for 10 seconds**, guided **registration** starts. It uses MediaPipe Face Mesh to measure head yaw so samples are collected across front, left and right zones.

---

## Models used

| Model | Purpose | How you get it |
|---|---|---|
| **YOLOv11m-face** (`yolov11m-face.pt`) | Face detection | Download manually (see below) |
| **InsightFace Buffalo_L, ArcFace part** | 512-D face embeddings | Downloaded automatically on first run |
| **MediaPipe Face Mesh** | Head pose (yaw) during registration only | Included in the `mediapipe` pip package |
| **Gender MLP** (`gender_model.pth` + `label_encoder.pkl`) | Male/Female classification from embeddings | Train it with the notebook (see below) |

The gender classifier is a small MLP: `512 → 128 → 64 → 2`, with ReLU and dropout 0.3. It is trained on ArcFace embeddings of the [UTKFace](https://susanqq.github.io/UTKFace/) dataset.

---

## Gender classifier: training and results

Training is done in `UTKFace_embedding_and_training.ipynb` (Google Colab, GPU recommended):

- **Part 1:** UTKFace → YOLO face crop → Buffalo_L 512-D embeddings. About 24,100 usable images (12,581 male, 11,523 female).
- **Part 2:** Stratified 70 / 15 / 15 train/val/test split, then training with AdamW, a cosine learning-rate schedule, early stopping (patience 10), class weights and label smoothing (0.05). It trains 5 seeds and keeps the best by validation loss.

![Training results](assets/training_results.jpg)

| Metric (test set, 3,616 samples) | Logistic regression baseline | MLP (512-128-64-2) |
|---|---|---|
| Accuracy | 80.8% | **92.5%** |
| Female F1 | 80.0% | **92.2%** |
| Male F1 | 81.4% | **92.7%** |

The MLP beats the linear baseline by about 12 points. The validation curve flattens after about 7 epochs while training accuracy keeps rising, so early stopping selects an early epoch.

---

## Project structure

```
GuardianFace/
├── main.py                              # Registration + recognition app
├── UTKFace_embedding_and_training.ipynb # Embedding extraction + gender model training (Colab)
├── assets/                              # README images
│   ├── recognition_demo.jpg
│   ├── system_workflow.jpg
│   └── training_results.jpg
├── models/                              # You create this (not in the repo)
│   ├── yolov11m-face.pt
│   ├── gender_model.pth
│   └── label_encoder.pkl
├── mp3/                                 # Voice clips (see "Voice prompts")
└── face_database.db                     # Created automatically on first run
```

---

## Installation

Developed and tested on **Windows with Python 3.13** and a webcam. A CUDA GPU is optional, since it runs on CPU too (around 10 FPS in the demo).

```bash
git clone https://github.com/menuka400/GuardianFace.git
cd GuardianFace

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install opencv-python numpy torch pygame mediapipe onnxruntime ultralytics insightface scikit-learn
```

Notes:
- For GPU, install a CUDA build of PyTorch and use `onnxruntime-gpu` instead of `onnxruntime`. The app uses CUDA automatically when it is available.
- `scikit-learn` is needed to load `label_encoder.pkl`.
- The code uses `mediapipe.solutions.face_mesh`, so use a MediaPipe version that still includes the legacy `solutions` API (0.10.x).
- On Windows, `insightface` may need the Microsoft C++ Build Tools to install.

---

## Download the models

### 1. YOLO face detector

Download `yolov11m-face.pt` from the [akanametov/yolo-face releases](https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11m-face.pt) and put it in `models/`:

```bash
mkdir models
curl -L -o models/yolov11m-face.pt https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11m-face.pt
```

### 2. Buffalo_L (ArcFace)

Nothing to do. InsightFace downloads it automatically the first time you run the app, and stores it in `~/.insightface/models/buffalo_l`.

### 3. Gender classifier (`gender_model.pth` and `label_encoder.pkl`)

Train it yourself with the notebook:

1. Open `UTKFace_embedding_and_training.ipynb` in Google Colab and set **Runtime → GPU**.
2. Run **Part 1** (it downloads UTKFace and extracts embeddings). It produces `real_outputs.zip`.
3. Run **Part 2** (training). It saves `gender_model.pth` and `label_encoder.pkl` to `/content/model_out`.
4. Run the final cell (**2.7**). It renames the weight keys (`net.0/3/6` → `fc1/fc2/fc3`) so they match the model class in `main.py`. **Do not skip this step**, or the weights will fail to load.
5. Download both files and put them in `models/`.

The notebook also downloads UTKFace from Google Drive. The original dataset is available at the [UTKFace page](https://susanqq.github.io/UTKFace/).

---

## Configure paths

The paths at the top of `main.py` are set for the author's machine. Change them to your own, for example:

```python
GENDER_MODEL_PATH  = "models/gender_model.pth"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"
YOLO_FACE_PATH     = "models/yolov11m-face.pt"
DB_PATH            = "face_database.db"
MP3_DIR            = "mp3"
```

---

## Usage

```bash
python main.py
```

On start, the app runs a quick diagnostic (camera, models, voice thread, database) and asks **"Clear existing database? (y/n)"**. Then you get a menu:

| Option | What it does |
|---|---|
| 1 | Start real-time face recognition (press **Q** to quit) |
| 2 | Register a new user |
| 3 | View registered users, see sample counts, or remove a user |
| 4 | Run system diagnostics |
| 5 | Exit |

### Registering a user

1. Choose **2** and enter a name.
2. **Front:** look straight at the camera (30 samples).
3. **Left:** slowly turn your head left. The yaw gauge shows each angle zone filling up.
4. **Right:** slowly turn your head right.
5. When all zones are full, the user is saved. Only the person being registered should be in front of the camera.

Registration collects up to 142 samples (30 front + 56 per side). It needs at least 30 samples in total, including 10 frontal ones, or it fails. Press **Q** or **Esc** to cancel.

### Recognition

- **Green box:** recognized user (name, gender, match score).
- **Orange box:** unknown face. Its **Register in Ns** countdown shows when registration will be offered.
- **Blue/amber box:** a face is being analyzed (window not full yet).

---

## Settings

These are at the top of `main.py`:

| Setting | Default | Meaning |
|---|---|---|
| `RECOGNITION_THRESHOLD` | 0.45 | Minimum similarity to accept a match |
| `RECOGNITION_MARGIN` | 0.05 | Required lead over the second-best user |
| `WINDOW_SIZE` / `MIN_WINDOW` | 5 / 3 | Frames used per decision / frames needed before deciding |
| `LOSE_AFTER` | 8 | Failed checks in a row before a known user is dropped |
| `UNKNOWN_REGISTER_SECONDS` | 10 | Unknown face duration before registration is offered |
| `MISSING_SECONDS` | 5 | Time a known user must be gone to count as missing |
| `MAX_FACES` | 6 | Maximum faces handled per frame |
| `MIN_FACE_SIZE` | 40 px | Smaller detected faces are ignored |
| `FRONTAL_TARGET` | 30 | Samples for the front pose |
| `SIDE_EDGES`, `SIDE_BIN_TARGETS` | 10 zones per side | Yaw zones and samples per zone |
| `DEBUG_SCORES` | True | Prints per-user scores about once a second |

---

## Voice prompts

Voice clips are pre-recorded MP3 files in the `mp3/` folder. The file name (without `.mp3`) is the clip name used in the code:

`greeting`, `look_straight`, `turn_left`, `turn_right`, `remind_straight`, `remind_left`, `remind_right`, `reg_complete`, `reg_failed`, `unrecognized`

You can record your own. If a clip is missing, the app prints a warning and carries on without it.

---

## Data storage

Everything is local:

- `face_database.db` (SQLite). The `users` table has one row per user. The `embeddings` table has one row per registration sample, and recognition matches against these.
- `user_data.json` has a readable summary of each registered user.

Face embeddings are biometric data. Keep these files private and don't commit them to a public repository.

---

## Limitations

- **No liveness or anti-spoofing.** A photo or video of a registered person shown to the camera may be accepted. Don't use this for security-critical access.
- **Gender estimation is binary** (Male/Female) and about 92.5% accurate on the UTKFace test set. It is a statistical guess from the face, can be wrong, and may perform differently across groups. Don't use it for decisions about people.
- Recognition accuracy depends on lighting, camera quality and how well the registration samples cover your face.
- The 10-second registration offer is a demo feature. Registration needs the unregistered person alone in front of the camera.

---

## Acknowledgements

- [InsightFace](https://github.com/deepinsight/insightface) (Buffalo_L / ArcFace)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and [akanametov/yolo-face](https://github.com/akanametov/yolo-face) weights
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Mesh
- [UTKFace dataset](https://susanqq.github.io/UTKFace/)

Check each model's and dataset's license before any commercial use. InsightFace pretrained models and UTKFace are intended for non-commercial research use.
