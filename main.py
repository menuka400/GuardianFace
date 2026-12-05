import cv2
import numpy as np
import sqlite3
import os
import time
import math
import json
import pickle
import queue
import logging
import threading
from collections import deque

import torch
import torch.nn as nn
import pygame
import mediapipe as mp  # Used ONLY for head pose (Face Mesh)
import onnxruntime as ort
from ultralytics import YOLO
from insightface.app import FaceAnalysis

# ===========================================================================
# PATHS
# ===========================================================================
GENDER_MODEL_PATH = r"C:\Users\menuk\Desktop\New folder (4)\gender_model.pth"
LABEL_ENCODER_PATH = r"C:\Users\menuk\Desktop\New folder (4)\label_encoder.pkl"
# Same YOLO face weights that were used in the Colab training pipeline
YOLO_FACE_PATH = r"C:\Users\menuk\Desktop\New folder (4)\yolov11m-face.pt"
DB_PATH = 'face_database.db'
# Folder with the pre-recorded voice clips (greeting.mp3, turn_left.mp3, ...)
MP3_DIR = r"C:\Users\menuk\Desktop\New folder (4)\mp3"

# ===========================================================================
# SETTINGS (tune these)
# ===========================================================================
# Camera
CAM_WIDTH, CAM_HEIGHT = 640, 480

# Recognition
RECOGNITION_THRESHOLD = 0.45   # best similarity must be above this
RECOGNITION_MARGIN = 0.05      # and ahead of the 2nd best user by this much
WINDOW_SIZE = 5                # frames used for one decision
MIN_WINDOW = 3                 # frames needed before deciding
LOSE_AFTER = 8                 # failed checks in a row before a known user is dropped
FACE_LOST_SECONDS = 1.0        # no face for this long resets the state
MISSING_SECONDS = 5.0          # known user gone this long -> "come back" voice
UNKNOWN_REGISTER_SECONDS = 10  # unknown face for this long -> start registration
DEBUG_SCORES = True            # print per-user scores about once a second

# Multi-face recognition
MAX_FACES = 6                  # max faces handled in one frame
MIN_FACE_SIZE = 40             # ignore detected faces smaller than this (pixels)
TRACK_IOU_MIN = 0.3            # box overlap needed to treat a face as the same person
MAX_LIST_ROWS = 4              # people listed in the bottom panel

# Registration (yaw = nose offset / face width, 0 = straight, <0 = left, >0 = right)
CENTER_YAW = 0.07                      # |yaw| below this counts as "looking straight"
# Finer angle zones per side (10 zones). The last zone is no longer a wide catch-all,
# so far turns get their own samples.
SIDE_EDGES = [0.08, 0.14, 0.20, 0.26, 0.32, 0.38, 0.44, 0.50, 0.56, 0.62, 0.70]
FRONTAL_TARGET = 30                    # samples when looking straight
# Samples wanted per zone, near-frontal to far side. Far angles get more samples.
# Must have len(SIDE_EDGES) - 1 entries.
SIDE_BIN_TARGETS = [4, 4, 4, 5, 5, 6, 6, 7, 7, 8]
SAMPLE_INTERVAL = 0.12                 # min seconds between saved samples
FAR_SAMPLE_INTERVAL = 0.25             # slower capture in far zones for more varied samples
FAR_ZONE_START = 5                     # zone index from which FAR_SAMPLE_INTERVAL applies
PHASE_TIMEOUT = 60.0                   # max seconds per phase
REMIND_AFTER = 5.0                     # seconds without progress before voice reminder
MAX_REMINDERS = 3
MIN_TOTAL_SAMPLES = 30
MIN_FRONTAL_SAMPLES = 10
YAW_GAUGE_RANGE = 0.75

# ===========================================================================
# COLORS (BGR) AND DRAWING HELPERS
# ===========================================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (245, 245, 245)
MUTED = (170, 170, 170)
PANEL = (28, 28, 28)
GOOD = (110, 205, 90)
WARN = (0, 185, 255)
BAD = (80, 80, 235)
ACCENT = (255, 175, 70)
GRAY_REGION = (95, 95, 95)


def blend(c1, c2, f):
    return tuple(int(a * (1 - f) + b * f) for a, b in zip(c1, c2))


def draw_rect_alpha(img, p1, p2, color, alpha=0.6):
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    img[y1:y2, x1:x2] = cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0)


def put_text(img, text, org, scale=0.6, color=WHITE, thickness=1, anchor="left"):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    if anchor == "center":
        x -= tw // 2
    elif anchor == "right":
        x -= tw
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
    return tw, th


def fit_text(text, max_chars):
    return text if len(text) <= max_chars else text[:max_chars - 2] + ".."


def draw_top_bar(img, left_text, right_text=""):
    W = img.shape[1]
    draw_rect_alpha(img, (0, 0), (W, 44), PANEL, 0.7)
    put_text(img, left_text, (14, 29), 0.7, WHITE, 2)
    if right_text:
        put_text(img, right_text, (W - 14, 29), 0.55, MUTED, 1, "right")


def draw_face_box(img, bbox, color, label=None):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        ty1 = max(46, y1 - th - 12)
        cv2.rectangle(img, (x1, ty1), (x1 + tw + 12, ty1 + th + 10), color, -1)
        cv2.putText(img, label, (x1 + 6, ty1 + th + 3), FONT, 0.55, (20, 20, 20), 1, cv2.LINE_AA)


# ===========================================================================
# GENDER MODEL
# ===========================================================================
class GenderClassifier(nn.Module):
    def __init__(self, input_dim=512):
        super(GenderClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)  # 2 classes: Male, Female
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")
print(f"Using device: {device}")

gender_model = GenderClassifier(input_dim=512).to(device)
try:
    gender_model.load_state_dict(torch.load(GENDER_MODEL_PATH, map_location=device))
    gender_model.to(device)
    gender_model.eval()
    print(f"Gender model loaded on {device}")
except Exception as e:
    print(f"Error loading gender model: {e}. Please ensure it matches 512D input size.")

with open(LABEL_ENCODER_PATH, 'rb') as f:
    label_encoder = pickle.load(f)
print(f"Label encoder classes: {label_encoder.classes_}")


def predict_gender(embedding):
    t = torch.from_numpy(embedding).float().unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(gender_model(t), dim=1).cpu().numpy()[0]
    idx = int(np.argmax(probs))
    return label_encoder.inverse_transform([idx])[0], float(probs[idx])


# ===========================================================================
# YOLO FACE DETECTOR + BUFFALO_L (ARCFACE) -- same as the training pipeline
# ===========================================================================
yolo_face = YOLO(YOLO_FACE_PATH)
print("YOLO face model loaded")

_available_providers = ort.get_available_providers()
_providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in _available_providers]
_app = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=["detection", "recognition"],
    providers=_providers,
)
_app.prepare(ctx_id=0 if use_cuda else -1, det_size=(640, 640))
rec_model = _app.models["recognition"]  # ArcFace -> 512D
print(f"Buffalo_L ArcFace loaded, providers: {rec_model.session.get_providers()}")

# MediaPipe: Face Mesh ONLY, used to read head turn (yaw)
mp_face_mesh = mp.solutions.face_mesh
my_face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

logging.basicConfig(level=logging.ERROR)


# Register SQLite converter for REAL type
def convert_real(value):
    if value is None:
        return 0.0
    if isinstance(value, bytes):
        try:
            return float(value.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            print(f"Warning: Invalid bytes in REAL column: {value}. Defaulting to 0.0")
            return 0.0
    return float(value)


sqlite3.register_converter("REAL", convert_real)


# ===========================================================================
# VOICE PROMPTS (pre-recorded MP3 clips, played in their own thread)
# ===========================================================================
class Speaker:
    """Plays pre-recorded MP3 clips in its own thread so the camera loop never blocks.
    say() takes a clip NAME (e.g. "greeting" -> greeting.mp3), not text."""
    def __init__(self):
        self.sounds = {}
        self.q = queue.Queue()
        self.last_key = None
        try:
            pygame.mixer.init()
            for fn in os.listdir(MP3_DIR):
                if fn.lower().endswith(".mp3"):
                    key = os.path.splitext(fn)[0]
                    try:
                        self.sounds[key] = pygame.mixer.Sound(os.path.join(MP3_DIR, fn))
                    except Exception as e:
                        print(f"Could not load {fn}: {e}")
            print(f"Loaded {len(self.sounds)} voice clips: {sorted(self.sounds)}")
        except Exception as e:
            print(f"Audio init error: {e}")
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def say(self, key, clear=False):
        """Queue a clip. clear=True stops the current clip and drops waiting ones."""
        if key not in self.sounds:
            print(f"Voice clip missing: {key}")
            return
        if clear:
            self.clear()
        elif key == self.last_key:   # same clip already playing or waiting: skip it
            return
        self.last_key = key
        self.q.put(key)

    def clear(self):
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            pygame.mixer.stop()      # cut off whatever is playing right now
        except Exception:
            pass
        self.last_key = None

    def close(self):
        self.clear()
        self.q.put(None)

    def _worker(self):
        while True:
            key = self.q.get()
            if key is None:
                break
            try:
                ch = self.sounds[key].play()
                while ch is not None and ch.get_busy():
                    time.sleep(0.03)
            except Exception as e:
                print(f"Audio error: {e}")
            if self.q.empty():
                self.last_key = None


speaker = Speaker()


# ===========================================================================
# MODELS / CAMERA / DETECTION / EMBEDDING
# ===========================================================================
def load_facenet():
    """Kept under the old name so existing calls still work.
    Returns the Buffalo_L ArcFace recognition model."""
    return rec_model


def initialize_detector():
    return yolo_face


def get_face_embedding(model, face_img):
    """Same recipe as the Colab training pipeline:
    YOLO crop -> resize 112x112 (BGR) -> Buffalo_L get_feat -> L2 normalize."""
    try:
        face = cv2.resize(face_img, (112, 112))
        feat = np.asarray(model.get_feat([face]), dtype=np.float32).reshape(-1)
        return feat / np.linalg.norm(feat)
    except Exception as e:
        print(f"Error generating embedding: {str(e)}")
        return None


def normalize(vec):
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def initialize_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open webcam")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    return cap


_cam_failures = 0


def capture_frame(cap):
    global _cam_failures
    ret, frame = cap.read()
    if not ret:
        _cam_failures += 1
        if _cam_failures > 100:
            _cam_failures = 0
            raise RuntimeError("Camera stopped responding")
        return None
    _cam_failures = 0
    return cv2.flip(frame, 1)


def detect_and_extract_features(model, frame):
    """YOLO face detection (best box) -> ArcFace embedding.
    Returns (embedding, face_roi, bbox) or (None, None, None)."""
    if frame is None:
        return None, None, None

    results = yolo_face(
        frame,
        conf=0.5,
        verbose=False,
        device=0 if use_cuda else "cpu",
    )[0]
    if len(results.boxes) == 0:
        return None, None, None

    b = int(results.boxes.conf.argmax())
    x1, y1, x2, y2 = results.boxes.xyxy[b].int().tolist()
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    face_roi = frame[y1:y2, x1:x2]
    if face_roi.size == 0:
        return None, None, None

    embedding = get_face_embedding(model, face_roi)
    if embedding is None:
        return None, None, None
    return embedding, face_roi, (x1, y1, x2, y2)


def get_head_yaw(frame):
    """MediaPipe Face Mesh only. Returns yaw = (nose - cheek midpoint) / face width.
    0 = straight, negative = turned left, positive = turned right. None if no face."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = my_face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None
    lm = results.multi_face_landmarks[0].landmark
    nose_x = lm[1].x
    cheek_a, cheek_b = lm[234].x, lm[454].x
    face_w = abs(cheek_b - cheek_a)
    if face_w < 1e-4:
        return None
    mid_x = (cheek_a + cheek_b) / 2
    return float(np.clip((nose_x - mid_x) / face_w, -1.0, 1.0))


# ===========================================================================
# DATABASE
# ===========================================================================
def create_database():
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    cursor = conn.cursor()
    # One row per user. facenet_embedding holds the normalized mean of the frontal
    # samples; kept for compatibility and NOT used for matching.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            facenet_embedding BLOB,
            gender TEXT,
            gender_probability REAL,
            registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # One row per registration sample (this is what recognition matches against)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS embeddings (
            row_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            pose TEXT,
            embedding BLOB NOT NULL
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_embeddings_user ON embeddings(user_id)')
    conn.commit()
    conn.close()


def load_templates():
    """Returns {user_id: (matrix [N, 512], gender)} with every stored sample."""
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    cursor = conn.cursor()
    cursor.execute('SELECT id, gender FROM users')
    genders = {row[0]: row[1] for row in cursor.fetchall()}
    templates = {}
    for user_id, gender in genders.items():
        cursor.execute('SELECT embedding FROM embeddings WHERE user_id = ?', (user_id,))
        rows = cursor.fetchall()
        if not rows:
            continue
        matrix = np.stack([np.frombuffer(r[0], dtype=np.float32) for r in rows])
        templates[user_id] = (matrix, gender)
        print(f"Loaded {matrix.shape[0]} samples for {user_id}, Gender: {gender}")
    conn.close()
    return templates


def evaluate_window(embeddings, templates):
    """Decision over a short window of frames. For each user: every frame's best
    sample similarity, averaged over the frames. Returns
    (best_user, best_score, second_best_score_or_None, best_user_gender, all_scores)."""
    frames = np.stack(embeddings)  # [F, 512]
    scores = {}
    for user_id, (matrix, _) in templates.items():
        sims = matrix @ frames.T  # [N, F]
        scores[user_id] = float(np.mean(sims.max(axis=0)))
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_user, best_score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else None
    return best_user, best_score, second, templates[best_user][1], scores


# ===========================================================================
# REGISTRATION
# ===========================================================================
assert len(SIDE_BIN_TARGETS) == len(SIDE_EDGES) - 1, "SIDE_BIN_TARGETS must match number of zones"
_side_targets = list(SIDE_BIN_TARGETS)

REG_PHASES = [
    {
        "key": "Frontal", "title": "Front", "side": 0,
        "instruction": "Look straight at the camera",
        "speech": "look_straight",
        "reminder": "remind_straight",
        "targets": [FRONTAL_TARGET],
    },
    {
        "key": "Left", "title": "Left", "side": -1,
        "instruction": "Slowly turn your head to the LEFT",
        "speech": "turn_left",
        "reminder": "remind_left",
        "targets": list(_side_targets),
    },
    {
        "key": "Right", "title": "Right", "side": 1,
        "instruction": "Slowly turn your head to the RIGHT",
        "speech": "turn_right",
        "reminder": "remind_right",
        "targets": list(_side_targets),
    },
]


def bin_index_for(phase, yaw):
    """Which invisible angle zone the current yaw falls into for this phase (or None)."""
    side = phase["side"]
    if side == 0:
        return 0 if abs(yaw) < CENTER_YAW else None
    if yaw * side <= 0:
        return None
    a = abs(yaw)
    if a < SIDE_EDGES[0]:
        return None
    for i in range(len(SIDE_EDGES) - 1):
        if a < SIDE_EDGES[i + 1]:
            return i
    return len(SIDE_EDGES) - 2


def draw_yaw_gauge(img, phase, counts, yaw, cx, y, width=360, height=18):
    width = min(width, img.shape[1] - 40)
    x0 = cx - width // 2
    R = YAW_GAUGE_RANGE

    def to_x(v):
        v = max(-R, min(R, v))
        return int(x0 + (v + R) / (2 * R) * width)

    cv2.rectangle(img, (x0, y), (x0 + width, y + height), (62, 62, 62), -1)

    regions = []
    if phase["side"] == 0:
        regions.append((-CENTER_YAW, CENTER_YAW, 0))
    else:
        s = phase["side"]
        for i in range(len(SIDE_EDGES) - 1):
            lo, hi = sorted((s * SIDE_EDGES[i], s * SIDE_EDGES[i + 1]))
            regions.append((lo, hi, i))

    for lo, hi, i in regions:
        frac = min(1.0, counts[i] / phase["targets"][i])
        col = blend(GRAY_REGION, GOOD, frac)
        cv2.rectangle(img, (to_x(lo) + 1, y + 2), (to_x(hi) - 1, y + height - 2), col, -1)

    cv2.line(img, (to_x(0), y - 3), (to_x(0), y + height + 3), (200, 200, 200), 1)
    cv2.rectangle(img, (x0, y), (x0 + width, y + height), (140, 140, 140), 1)

    if yaw is not None:
        mx = to_x(yaw)
        cv2.line(img, (mx, y - 5), (mx, y + height + 5), WHITE, 2)
        pts = np.array([[mx - 5, y - 10], [mx + 5, y - 10], [mx, y - 3]], np.int32)
        cv2.fillPoly(img, [pts], WHITE)

    put_text(img, "LEFT", (x0, y + height + 18), 0.45, MUTED, 1, "left")
    put_text(img, "RIGHT", (x0 + width, y + height + 18), 0.45, MUTED, 1, "right")
    return x0 + width


def draw_registration_ui(img, user_name, p_idx, n_phases, phase, counts, yaw, bbox,
                         message, msg_color, overall, total_samples, gender_text):
    H, W = img.shape[:2]
    draw_top_bar(img, f"REGISTERING: {fit_text(user_name, 18)}",
                 f"Step {p_idx + 1} of {n_phases}  |  {phase['title']}")

    # Instruction banner
    draw_rect_alpha(img, (0, 52), (W, 120), PANEL, 0.6)
    put_text(img, phase["instruction"], (W // 2, 84), 0.85, WHITE, 2, "center")
    put_text(img, message, (W // 2, 110), 0.55, msg_color, 1, "center")

    # Face box
    if bbox is not None:
        draw_face_box(img, bbox, msg_color)

    # Direction arrow
    if phase["side"] < 0:
        cv2.arrowedLine(img, (120, H // 2), (50, H // 2), ACCENT, 5, tipLength=0.4)
    elif phase["side"] > 0:
        cv2.arrowedLine(img, (W - 120, H // 2), (W - 50, H // 2), ACCENT, 5, tipLength=0.4)

    # Bottom panel
    draw_rect_alpha(img, (0, H - 122), (W, H), PANEL, 0.7)
    gauge_right = draw_yaw_gauge(img, phase, counts, yaw, W // 2, H - 106)
    yaw_text = f"yaw {yaw:+.2f}" if yaw is not None else "yaw --"
    put_text(img, yaw_text, (gauge_right + 12, H - 92), 0.45, MUTED, 1, "left")

    # Overall progress bar
    bx1, bx2, by1, by2 = 20, W - 20, H - 52, H - 38
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (70, 70, 70), -1)
    fill_x = bx1 + int((bx2 - bx1) * max(0.0, min(1.0, overall)))
    if fill_x > bx1:
        cv2.rectangle(img, (bx1, by1), (fill_x, by2), GOOD, -1)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (140, 140, 140), 1)

    put_text(img, f"Samples: {total_samples}   |   Gender estimate: {gender_text}",
             (20, H - 14), 0.5, MUTED, 1, "left")
    put_text(img, f"{int(overall * 100)}% complete", (W - 20, H - 14), 0.5, WHITE, 1, "right")


def show_result_screen(win, frame, title, subtitle, color, ms=1500):
    if frame is None:
        return
    img = frame.copy()
    H, W = img.shape[:2]
    draw_rect_alpha(img, (0, 0), (W, H), (0, 0, 0), 0.6)
    put_text(img, title, (W // 2, H // 2 - 8), 1.0, color, 2, "center")
    put_text(img, subtitle, (W // 2, H // 2 + 30), 0.6, WHITE, 1, "center")
    cv2.imshow(win, img)
    cv2.waitKey(ms)


def register_user(user_name):
    create_database()
    model = load_facenet()
    cap = initialize_camera()
    win = "Registration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    samples = []       # (pose_label, embedding)
    gender_votes = []  # (label, probability)
    n_phases = len(REG_PHASES)
    cancelled = False
    last_frame = None

    print(f"Registering user '{user_name}'. Follow the voice and on-screen instructions. Press 'q' to cancel.")

    for p_idx, phase in enumerate(REG_PHASES):
        targets = phase["targets"]
        counts = [0] * len(targets)
        phase_start = time.time()
        last_activity = phase_start
        last_sample_time = 0.0
        reminders = 0
        speaker.say(phase["speech"], clear=True)

        while True:
            frame = capture_frame(cap)
            if frame is None:
                continue
            last_frame = frame
            now = time.time()

            embedding, roi, bbox = detect_and_extract_features(model, frame)
            yaw = get_head_yaw(frame) if embedding is not None else None
            bi = bin_index_for(phase, yaw) if yaw is not None else None

            # Save a sample only if the head really is in an unfilled angle zone
            min_gap = SAMPLE_INTERVAL if bi is None or bi < FAR_ZONE_START else FAR_SAMPLE_INTERVAL
            if (embedding is not None and bi is not None and counts[bi] < targets[bi]
                    and now - last_sample_time >= min_gap):
                samples.append((phase["key"], embedding))
                counts[bi] += 1
                last_sample_time = now
                last_activity = now
                gender_votes.append(predict_gender(embedding))

            # Status message
            if embedding is None:
                msg, msg_color = "No face detected - please move into view", BAD
            elif yaw is None:
                msg, msg_color = "Looking for your face...", MUTED
            elif phase["side"] == 0:
                if abs(yaw) < CENTER_YAW:
                    msg, msg_color = "Hold still - capturing", GOOD
                else:
                    msg, msg_color = "Please look straight at the camera", WARN
            else:
                side_name = "left" if phase["side"] < 0 else "right"
                if yaw * phase["side"] < SIDE_EDGES[0]:
                    msg, msg_color = f"Please turn your head slowly to the {side_name}", WARN
                elif bi is not None and counts[bi] >= targets[bi]:
                    msg, msg_color = "This angle is done - keep turning slowly", ACCENT
                else:
                    msg, msg_color = "Great - hold steady", GOOD

            # Voice reminder if nothing useful happened for a while
            if now - last_activity > REMIND_AFTER and reminders < MAX_REMINDERS:
                speaker.say(phase["reminder"], clear=True)
                reminders += 1
                last_activity = now

            # Progress
            phase_frac = sum(min(c, t) for c, t in zip(counts, targets)) / sum(targets)
            overall = (p_idx + phase_frac) / n_phases
            if gender_votes:
                labels = [g for g, _ in gender_votes]
                top = max(set(labels), key=labels.count)
                gender_text = f"{top} ({np.mean([p for g, p in gender_votes if g == top]):.2f})"
            else:
                gender_text = "--"

            display = frame.copy()
            draw_registration_ui(display, user_name, p_idx, n_phases, phase, counts, yaw, bbox,
                                 msg, msg_color, overall, len(samples), gender_text)
            cv2.imshow(win, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                cancelled = True
                break

            if all(c >= t for c, t in zip(counts, targets)):
                print(f"{phase['title']} phase complete: {counts}")
                break
            if now - phase_start > PHASE_TIMEOUT:
                print(f"{phase['title']} phase timed out with samples per zone {counts}")
                break

        if cancelled:
            break

    if cancelled:
        cap.release()
        cv2.destroyAllWindows()
        speaker.clear()
        print("Registration cancelled.")
        return False

    pose_counts = {}
    for pose, _ in samples:
        pose_counts[pose] = pose_counts.get(pose, 0) + 1

    if len(samples) < MIN_TOTAL_SAMPLES or pose_counts.get("Frontal", 0) < MIN_FRONTAL_SAMPLES:
        print(f"Insufficient samples collected: {pose_counts}. "
              f"Need at least {MIN_TOTAL_SAMPLES} total and {MIN_FRONTAL_SAMPLES} frontal. Registration failed.")
        speaker.say("reg_failed", clear=True)
        show_result_screen(win, last_frame, "Registration failed", "Not enough face samples. Please try again.", BAD)
        cap.release()
        cv2.destroyAllWindows()
        return False

    # Summary embedding kept in the users table (frontal mean, re-normalized)
    frontal = [e for p, e in samples if p == "Frontal"]
    summary_embedding = normalize(np.mean(frontal, axis=0)).astype(np.float32)

    labels = [g for g, _ in gender_votes]
    if labels:
        final_gender = max(set(labels), key=labels.count)
        final_prob = float(np.mean([p for g, p in gender_votes if g == final_gender]))
        print(f"Final gender: {final_gender} with average probability {final_prob:.2f}")
    else:
        final_gender, final_prob = "Unknown", 0.0
        print("No gender predictions made.")

    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    cursor = conn.cursor()
    cursor.execute(
        'INSERT OR REPLACE INTO users (id, facenet_embedding, gender, gender_probability) VALUES (?, ?, ?, ?)',
        (user_name, summary_embedding.tobytes(), final_gender, final_prob)
    )
    cursor.execute('DELETE FROM embeddings WHERE user_id = ?', (user_name,))
    cursor.executemany(
        'INSERT INTO embeddings (user_id, pose, embedding) VALUES (?, ?, ?)',
        [(user_name, pose, emb.astype(np.float32).tobytes()) for pose, emb in samples]
    )
    conn.commit()
    conn.close()
    print(f"Stored samples per pose: {pose_counts}")

    user_data = {
        "id": user_name,
        "gender": final_gender,
        "gender_probability": float(final_prob),
        "samples": pose_counts,
        "registration_date": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }
    json_file_path = "user_data.json"
    try:
        existing_data = []
        if os.path.exists(json_file_path):
            with open(json_file_path, 'r') as f:
                existing_data = json.load(f)
        for i, entry in enumerate(existing_data):
            if entry["id"] == user_name:
                existing_data[i] = user_data
                break
        else:
            existing_data.append(user_data)
        with open(json_file_path, 'w') as f:
            json.dump(existing_data, f, indent=4)
        print(f"User '{user_name}' data saved to {json_file_path}")
    except Exception as e:
        print(f"Error saving to JSON file: {str(e)}")

    print(f"User '{user_name}' registered successfully with {len(samples)} samples and gender '{final_gender}'.")
    speaker.say("reg_complete", clear=True)
    show_result_screen(win, last_frame, "Registration complete",
                       f"{user_name}  |  {len(samples)} samples saved", GOOD)
    cap.release()
    cv2.destroyAllWindows()
    return True


# ===========================================================================
# RECOGNITION
# ===========================================================================
# ---------------------------------------------------------------------------
# Multi-face detection and tracking
# ---------------------------------------------------------------------------
def detect_all_faces(model, frame):
    """YOLO detects every face in the frame (up to MAX_FACES, biggest confidence first),
    then ArcFace embeds all crops in one batch.
    Returns a list of (embedding, bbox)."""
    if frame is None:
        return []
    results = yolo_face(
        frame,
        conf=0.5,
        verbose=False,
        device=0 if use_cuda else "cpu",
    )[0]
    if len(results.boxes) == 0:
        return []

    order = results.boxes.conf.argsort(descending=True).tolist()
    boxes, crops = [], []
    for i in order:
        if len(boxes) >= MAX_FACES:
            break
        x1, y1, x2, y2 = results.boxes.xyxy[i].int().tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
            continue
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        boxes.append((x1, y1, x2, y2))
        crops.append(cv2.resize(crop, (112, 112)))
    if not crops:
        return []

    try:
        feats = np.asarray(model.get_feat(crops), dtype=np.float32).reshape(len(crops), -1)
    except Exception as e:
        print(f"Error generating embeddings: {str(e)}")
        return []
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-9)
    return list(zip(feats, boxes))


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


class FaceTrack:
    """One person on screen. Keeps its own frame window, identity and timers,
    so every face is recognized independently."""
    _next_id = 1

    def __init__(self, bbox, now):
        self.id = FaceTrack._next_id
        FaceTrack._next_id += 1
        self.bbox = bbox
        self.window = deque(maxlen=WINDOW_SIZE)
        self.identity = None
        self.fail_streak = 0
        self.unknown_since = None
        self.last_seen = now
        self.seen_now = True
        self.all_scores = {}
        self.best_score = None
        self.passed_user = None
        self.evaluated = False


def match_tracks(tracks, detections):
    """Greedy matching of detections to existing tracks (IoU, with a centre-distance
    fallback for fast movement). Returns (matches [(track_idx, det_idx)], new_det_idxs)."""
    pairs = []
    for ti, t in enumerate(tracks):
        for di, (_, box) in enumerate(detections):
            s = box_iou(t.bbox, box)
            if s < TRACK_IOU_MIN:
                tcx, tcy = (t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2
                dcx, dcy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                size = max(t.bbox[2] - t.bbox[0], box[2] - box[0], 1)
                d = math.hypot(tcx - dcx, tcy - dcy) / size
                s = 0.05 * (1 - d / 0.6) if d < 0.6 else 0.0
            if s > 0:
                pairs.append((s, ti, di))
    pairs.sort(reverse=True)

    used_t, used_d, matches = set(), set(), []
    for _, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        matches.append((ti, di))
    new_dets = [di for di in range(len(detections)) if di not in used_d]
    return matches, new_dets


# ---------------------------------------------------------------------------
# Recognition UI (all faces)
# ---------------------------------------------------------------------------
def draw_recognition_ui(img, fps, people):
    """people: list of dicts with bbox, status, name, score, gender, gender_sub, hint."""
    H, W = img.shape[:2]
    colors = {"recognized": GOOD, "unknown": WARN, "analyzing": ACCENT}
    people = sorted(people, key=lambda p: p["bbox"][0])  # left to right

    draw_top_bar(img, f"FACE RECOGNITION  |  {len(people)} face(s)",
                 f"FPS {fps:4.1f}   |   Q to quit")

    for p in people:
        color = colors[p["status"]]
        if p["status"] == "recognized":
            tag = f"{fit_text(p['name'], 14)} | {p['gender']}"
        elif p["status"] == "unknown":
            tag = f"Unknown | {p['gender']}"
        else:
            tag = f"Analyzing | {p['gender']}"
        draw_face_box(img, p["bbox"], color, tag)

    rows = people[:MAX_LIST_ROWS]
    ph = 36 + 24 * max(1, len(rows))
    panel_color = colors[rows[0]["status"]] if rows else BAD
    draw_rect_alpha(img, (0, H - ph), (W, H), PANEL, 0.72)
    cv2.line(img, (0, H - ph), (W, H - ph), panel_color, 2)

    cols = [int(W * 0.04), int(W * 0.34), int(W * 0.62), int(W * 0.76)]
    hy = H - ph + 20
    for label, x in zip(("IDENTITY", "GENDER", "MATCH", "INFO"), cols):
        put_text(img, label, (x, hy), 0.42, MUTED, 1)

    if not rows:
        put_text(img, "No face - move into view", (cols[0], hy + 28), 0.6, BAD, 1)
        return

    for i, p in enumerate(rows):
        y = hy + 26 + 24 * i
        color = colors[p["status"]]
        title = {"recognized": fit_text(p["name"] or "", 14), "unknown": "Unknown",
                 "analyzing": "Analyzing..."}[p["status"]]
        put_text(img, f"{i + 1}. {title}", (cols[0], y), 0.6, color, 2)
        put_text(img, p["gender_text"], (cols[1], y), 0.6, WHITE, 1)
        put_text(img, f"{p['score']:.2f}" if p["score"] is not None else "--",
                 (cols[2], y), 0.6, WHITE, 1)
        if p["hint"]:
            put_text(img, p["hint"], (cols[3], y), 0.42, MUTED, 1)
    if len(people) > len(rows):
        put_text(img, f"+{len(people) - len(rows)} more", (W - 14, H - 8), 0.42, MUTED, 1, "right")


# ---------------------------------------------------------------------------
# Recognition loop (multi-face)
# ---------------------------------------------------------------------------
def recognize_face():
    model = load_facenet()
    templates = load_templates()
    if not templates:
        print("No users registered in the database.")
        return

    cap = initialize_camera()
    win = "Recognition"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("Starting face recognition. Press 'q' to stop...")

    tracks = []
    user_state = {}   # user -> {"last_seen": t, "said_missing": bool}
    fps = 0.0
    prev_time = time.time()
    last_debug = 0.0

    while True:
        frame = capture_frame(cap)
        if frame is None:
            continue
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = (1.0 / dt) if fps == 0 else 0.9 * fps + 0.1 * (1.0 / dt)

        # ---- detect every face and update tracks ----
        detections = detect_all_faces(model, frame)
        for t in tracks:
            t.seen_now = False
            t.evaluated = False
            t.passed_user = None
        matches, new_dets = match_tracks(tracks, detections)
        for ti, di in matches:
            emb, box = detections[di]
            t = tracks[ti]
            t.bbox, t.last_seen, t.seen_now = box, now, True
            t.window.append(emb)
        for di in new_dets:
            emb, box = detections[di]
            t = FaceTrack(box, now)
            t.window.append(emb)
            tracks.append(t)
        tracks = [t for t in tracks if now - t.last_seen <= FACE_LOST_SECONDS]
        active = [t for t in tracks if t.seen_now]

        # ---- score every face against every registered user ----
        candidates = []
        debug_lines = []
        for t in sorted(active, key=lambda t: t.bbox[0]):
            if len(t.window) < MIN_WINDOW:
                continue
            user, best_score, second, _, all_scores = evaluate_window(list(t.window), templates)
            t.all_scores, t.best_score, t.evaluated = all_scores, best_score, True
            passed = best_score > RECOGNITION_THRESHOLD and (
                second is None or best_score - second >= RECOGNITION_MARGIN)
            if passed:
                t.passed_user = user
                candidates.append((best_score, t, user))
            debug_lines.append(f"Face{t.id}: " + ", ".join(f"{u}={s:.3f}" for u, s in all_scores.items()))

        if DEBUG_SCORES and debug_lines and now - last_debug >= 1.0:
            print(" | ".join(debug_lines))
            last_debug = now

        # One name can belong to only one face: the best score wins
        candidates.sort(key=lambda c: c[0], reverse=True)
        claimed = {}
        for _, t, user in candidates:
            if user not in claimed:
                claimed[user] = t

        for t in active:
            if not t.evaluated:
                continue
            if t.passed_user is not None and claimed.get(t.passed_user) is t:
                t.identity = t.passed_user
                t.fail_streak = 0
                t.unknown_since = None
            else:
                t.fail_streak += 1
                if t.identity is not None and t.fail_streak >= LOSE_AFTER:
                    t.identity = None
                if t.identity is None and t.unknown_since is None:
                    t.unknown_since = now

        # A face that still holds a name another face just won loses it
        for user, owner in claimed.items():
            for t in active:
                if t is not owner and t.identity == user:
                    t.identity = None
                    if t.unknown_since is None:
                        t.unknown_since = now

        # ---- build what to draw ----
        people = []
        for t in active:
            person = {"bbox": t.bbox, "name": None, "score": None, "hint": ""}
            mean_emb = normalize(np.mean(t.window, axis=0)).astype(np.float32)

            if t.identity is not None:
                person["status"] = "recognized"
                person["name"] = t.identity
                person["score"] = t.all_scores.get(t.identity, t.best_score)
                person["gender"] = templates[t.identity][1]
                person["gender_text"] = f"{person['gender']} (registered)"
                person["hint"] = "Registered user"
            else:
                label, prob = predict_gender(mean_emb)
                person["gender"] = label
                person["gender_text"] = f"{label} ({prob * 100:.0f}%)"
                person["score"] = t.best_score
                if not t.evaluated:
                    person["status"] = "analyzing"
                else:
                    person["status"] = "unknown"
                    remaining = max(0.0, UNKNOWN_REGISTER_SECONDS - (now - (t.unknown_since or now)))
                    person["hint"] = f"Register in {math.ceil(remaining)}s"
            people.append(person)

        # ---- voice: greet / miss / welcome back, per registered user ----
        present = {t.identity for t in active if t.identity}
        for user in present:
            st = user_state.get(user)
            if st is None:
                user_state[user] = {"last_seen": now, "said_missing": False}
                greeting = f"Hello {user}, how's your day?"
                print(greeting)
                speaker.say("greeting")
            else:
                if st["said_missing"]:
                    st["said_missing"] = False
                    welcome = f"{user}, welcome back I miss you!"
                    print(welcome)
                st["last_seen"] = now
        for user, st in user_state.items():
            if user not in present and not st["said_missing"] and now - st["last_seen"] >= MISSING_SECONDS:
                st["said_missing"] = True
                msg = f"{user}, where you go come back I need you!"
                print(msg)

        display = frame.copy()
        draw_recognition_ui(display, fps, people)
        cv2.imshow(win, display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            speaker.clear()
            return

        # ---- an unknown face stayed long enough -> offer registration ----
        waiting = [t for t in active if t.identity is None and t.unknown_since is not None
                   and now - t.unknown_since >= UNKNOWN_REGISTER_SECONDS]
        if waiting:
            target = min(waiting, key=lambda t: t.unknown_since)
            print(f"Unknown face detected for {UNKNOWN_REGISTER_SECONDS} seconds. Initiating registration...")
            speaker.say("unrecognized", clear=True)
            cap.release()
            cv2.destroyAllWindows()

            print("NOTE: during registration only the person being registered should be in front of the camera.")
            user_name = input("Unrecognized face detected. Please enter your name to register: ").strip()
            if user_name:
                success = register_user(user_name)
                print("Registration complete. Resuming recognition..." if success
                      else "Registration failed. Resuming recognition...")
                templates = load_templates()
            else:
                print("No name provided. Resuming recognition...")

            cap = initialize_camera()
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            tracks = []
            prev_time = time.time()


# ===========================================================================
# VIEW REGISTERED USERS
# ===========================================================================
def view_registered_users():
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    cursor = conn.cursor()
    cursor.execute('SELECT id, registration_date, gender, gender_probability FROM users')
    users = cursor.fetchall()
    conn.close()

    if not users:
        print("No users registered.")
        return

    while True:
        print("\nRegistered Users:")
        for i, (user_id, reg_date, gender, gender_prob) in enumerate(users, 1):
            print(f"{i}. {user_id} (registered: {reg_date}, Gender: {gender}, Prob: {gender_prob:.2f})")
        print("\nOptions:")
        print("1. View user details")
        print("2. Remove a user")
        print("3. Back to main menu")

        choice = input("Enter your choice (1-3): ").strip()

        if choice == '1':
            user_num = input("Enter user number to view details: ").strip()
            try:
                user_idx = int(user_num) - 1
                if 0 <= user_idx < len(users):
                    user_id = users[user_idx][0]
                    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
                    cursor = conn.cursor()
                    cursor.execute('SELECT gender, gender_probability FROM users WHERE id = ?', (user_id,))
                    gender, gender_prob = cursor.fetchone()
                    cursor.execute('SELECT pose, COUNT(*) FROM embeddings WHERE user_id = ? GROUP BY pose', (user_id,))
                    pose_rows = cursor.fetchall()
                    conn.close()
                    print(f"\nDetails for '{user_id}':")
                    print("ArcFace embedding size: 512")
                    for pose, count in pose_rows:
                        print(f"  {pose}: {count} samples")
                    print(f"Gender: {gender} (Probability: {gender_prob:.2f})")
                else:
                    print("Invalid user number.")
            except ValueError:
                print("Please enter a valid number.")

        elif choice == '2':
            user_num = input("Enter user number to remove: ").strip()
            try:
                user_idx = int(user_num) - 1
                if 0 <= user_idx < len(users):
                    user_id = users[user_idx][0]
                    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
                    cursor = conn.cursor()
                    cursor.execute('DELETE FROM embeddings WHERE user_id = ?', (user_id,))
                    cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
                    conn.commit()
                    conn.close()
                    print(f"User '{user_id}' removed.")
                    users.pop(user_idx)
                else:
                    print("Invalid user number.")
            except ValueError:
                print("Please enter a valid number.")

        elif choice == '3':
            break

        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


# ===========================================================================
# ERROR HANDLING, DIAGNOSTICS, MENU
# ===========================================================================
def safe_operation(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            print(f"\nError occurred: {str(e)}")
            print("Please try again or contact support if the issue persists.")
            cv2.destroyAllWindows()
            return None
    return wrapper


def run_diagnostics():
    print("\nRunning system diagnostics...")

    try:
        cap = initialize_camera()
        ret, frame = cap.read()
        if ret:
            print(f"✓ Camera initialization successful ({frame.shape[1]}x{frame.shape[0]})")
        else:
            print("✗ Camera not working properly")
        cap.release()
    except Exception as e:
        print(f"✗ Camera error: {str(e)}")
        return False

    if load_facenet() is not None:
        print("✓ Buffalo_L ArcFace model loaded successfully")
    else:
        print("✗ ArcFace model failed to load")
        return False

    if initialize_detector() is not None:
        print("✓ YOLO face detector loaded successfully")
    else:
        print("✗ YOLO face detector failed to load")
        return False

    print("✓ Voice (text to speech) thread running" if speaker.thread.is_alive()
          else "✗ Voice thread not running")

    try:
        create_database()
        conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM users')
        user_count = cursor.fetchone()[0]
        cursor.execute('SELECT COUNT(*) FROM embeddings')
        sample_count = cursor.fetchone()[0]
        conn.close()
        print(f"✓ Database check successful ({user_count} users, {sample_count} stored samples)")
    except Exception as e:
        print(f"✗ Database error: {str(e)}")
        return False

    print("\nAll diagnostics passed successfully!")
    return True


def main_menu():
    print("\nInitializing system...")
    if not run_diagnostics():
        print("\nSystem diagnostics failed. Please check the errors above.")
        return

    while True:
        print("\n=== Lightweight Face Recognition System ===")
        print("1. Start face recognition in real time")
        print("2. Register a new user")
        print("3. View registered users")
        print("4. Run system diagnostics")
        print("5. Exit")

        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == '1':
            safe_operation(recognize_face)()

        elif choice == '2':
            user_name = input("Enter user name: ").strip()
            if user_name:
                safe_operation(register_user)(user_name)
            else:
                print("User name cannot be empty.")

        elif choice == '3':
            safe_operation(view_registered_users)()

        elif choice == '4':
            safe_operation(run_diagnostics)()

        elif choice == '5':
            print("\nShutting down system...")
            print("Thank you for using the Face Recognition System")
            break

        else:
            print("Invalid choice. Please enter a number between 1 and 5.")


# ===========================================================================
# ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    try:
        if os.path.exists(DB_PATH) and input("Clear existing database? (y/n): ").lower() == 'y':
            os.remove(DB_PATH)
            print("Old database cleared. Please re-register users.")

        main_menu()

    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Shutting down...")
    except Exception as e:
        print(f"\nUnexpected error occurred: {str(e)}")
        print("Please restart the program or contact support.")
    finally:
        speaker.close()
        cv2.destroyAllWindows()