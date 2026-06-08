from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"

DEFAULT_MODEL_PATH = MODEL_DIR / "yoga_rf_model.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.pkl"
METRICS_PATH = MODEL_DIR / "metrics.pkl"

# Folder names in the Kaggle YogaPoses dataset -> display labels.
POSE_FOLDER_MAPPING = {
    "downdog": "Downdog",
    "goddess": "Goddess",
    "plank": "Plank",
    "tree": "Tree",
    "warrior2": "Warrior II",
}

# The model is trained using this exact order. Do not change the order unless you retrain.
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
