from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"

DEFAULT_MODEL_PATH = MODEL_DIR / "yoga_rf_model.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.pkl"
METRICS_PATH = MODEL_DIR / "metrics.pkl"

# Folder names in the YogaPoses dataset -> display labels.
POSE_FOLDER_MAPPING = {
    "downdog": "Downdog",
    "goddess": "Goddess",
    "plank": "Plank",
    "tree": "Tree",
    "warrior2": "Warrior II",
}

# The Random Forest is trained using this exact feature order.
# Optical-flow, stability, hold-time and pose-quality values are runtime analytics;
# they are intentionally not classifier inputs because the training dataset is static images.
FEATURE_NAMES = [
    "left_elbow_angle",
    "right_elbow_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "left_hip_angle",
    "right_hip_angle",
    "left_knee_angle",
    "right_knee_angle",
    "stance_width_norm",
    "left_hip_knee_dist_norm",
    "right_hip_knee_dist_norm",
    "left_heel_right_knee_dist_norm",
    "right_heel_left_knee_dist_norm",
    "silhouette_area",
    "silhouette_perimeter",
    "silhouette_compactness",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# Runtime decision thresholds.
MIN_POSE_CONFIDENCE = 45.0
MIN_PROBABILITY_MARGIN = 7.0
MIN_LANDMARK_VISIBILITY = 0.20

# Temporal processing settings.
FEATURE_EMA_ALPHA = 0.35
PREDICTION_SMOOTH_WINDOW = 5
FEEDBACK_PERSIST_FRAMES = 4
FEEDBACK_CLEAR_FRAMES = 3

# Hold-quality thresholds. These are engineering heuristics, not clinical values.
MIN_HOLD_QUALITY = 65.0
MIN_HOLD_STABILITY = 60.0
