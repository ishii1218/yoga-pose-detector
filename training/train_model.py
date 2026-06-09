from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from tqdm import tqdm

from src.config import (
    FEATURE_NAMES,
    FEATURE_NAMES_PATH,
    IMAGE_EXTENSIONS,
    METRICS_PATH,
    POSE_FOLDER_MAPPING,
)
from src.feature_extractor import construct_feature_vector, extract_cv_features
from src.pose_detector import resize_with_aspect_ratio


def _get_mp_pose():
    from mediapipe.python.solutions import pose

    return pose


mp_pose = _get_mp_pose()


def extract_features_from_image(image_path: Path, pose_detector) -> Optional[List[float]]:
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    # Training and runtime use the same maximum width so resolution-normalized
    # shape extraction and pose estimation see consistent inputs.
    image = resize_with_aspect_ratio(image, max_width=960)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(rgb)
    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark
    cv_features = extract_cv_features(image, landmarks)
    return construct_feature_vector(landmarks, cv_features, min_visibility=0.15)


def build_feature_dataset(dataset_path: Path, csv_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, float | str]] = []

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as pose_detector:
        folders = [folder for folder in dataset_path.iterdir() if folder.is_dir()]
        for folder in folders:
            folder_name = folder.name.lower()
            if folder_name not in POSE_FOLDER_MAPPING:
                print(f"Skipping unknown folder: {folder.name}")
                continue

            pose_class = POSE_FOLDER_MAPPING[folder_name]
            image_files = [path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS]
            print(f"\nProcessing {pose_class}: {len(image_files)} images")

            success_count = 0
            for image_file in tqdm(image_files):
                features = extract_features_from_image(image_file, pose_detector)
                if features is None:
                    continue

                row = {name: value for name, value in zip(FEATURE_NAMES, features)}
                row["pose_class"] = pose_class
                row["source_image"] = str(image_file)
                rows.append(row)
                success_count += 1

            print(f"Valid pose samples: {success_count}")

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\nSaved feature CSV: {csv_path}")
    print(f"Dataset shape: {df.shape}")
    if not df.empty:
        print("\nClass distribution:")
        print(df["pose_class"].value_counts())
    return df


def _prepare_training_arrays(df: pd.DataFrame):
    missing = [name for name in FEATURE_NAMES + ["pose_class"] if name not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    clean = df.copy()
    clean[FEATURE_NAMES] = clean[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    clean = clean.dropna(subset=FEATURE_NAMES + ["pose_class"]).reset_index(drop=True)

    # Explicit NumPy conversion avoids Arrow-backed pandas indexing issues in Colab.
    X = clean[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = clean["pose_class"].astype(str).to_numpy()
    return clean, X, y


def train_model(df: pd.DataFrame, output_model_path: Path) -> Dict:
    if df.empty:
        raise RuntimeError("No valid pose samples were extracted. Check dataset path and image quality.")

    clean_df, X, y = _prepare_training_arrays(df)
    if len(np.unique(y)) < 2:
        raise RuntimeError("At least two pose classes are required for training.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, 16, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    base_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    min_class_count = int(pd.Series(y_train).value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise RuntimeError("Each pose class needs at least two training samples for stratified validation.")

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    best_model = RandomForestClassifier(
        **grid_search.best_params_,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    feature_importance = {
        name: float(value)
        for name, value in sorted(
            zip(FEATURE_NAMES, best_model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    metrics = {
        "best_params": grid_search.best_params_,
        "best_cv_f1_weighted": float(grid_search.best_score_),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "precision_weighted": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classes": list(best_model.classes_),
        "feature_names": FEATURE_NAMES,
        "feature_importance": feature_importance,
        "valid_samples": int(len(clean_df)),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_model_path)
    joblib.dump(FEATURE_NAMES, FEATURE_NAMES_PATH)
    joblib.dump(metrics, METRICS_PATH)

    metrics_json_path = output_model_path.parent / "metrics.json"
    metrics_json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nMODEL PERFORMANCE")
    print("=" * 60)
    print(f"Best parameters : {metrics['best_params']}")
    print(f"Accuracy        : {metrics['accuracy']:.4f}")
    print(f"F1 weighted     : {metrics['f1_weighted']:.4f}")
    print(f"Precision       : {metrics['precision_weighted']:.4f}")
    print(f"Recall          : {metrics['recall_weighted']:.4f}")
    print(f"\nSaved model     : {output_model_path}")
    print(f"Saved metrics   : {metrics_json_path}")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train the enhanced Yoga Pose Random Forest model.")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path containing downdog, goddess, plank, tree and warrior2 folders.",
    )
    parser.add_argument(
        "--csv",
        default=str(ROOT / "training" / "pose_samples.csv"),
        help="Where to save/load the extracted feature CSV.",
    )
    parser.add_argument(
        "--model",
        default=str(ROOT / "models" / "yoga_rf_model.pkl"),
        help="Where to save the trained model.",
    )
    parser.add_argument(
        "--use-existing-csv",
        action="store_true",
        help="Skip image extraction and train using the CSV path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    csv_path = Path(args.csv)
    model_path = Path(args.model)

    if args.use_existing_csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")
        df = build_feature_dataset(dataset_path, csv_path)

    train_model(df, model_path)


if __name__ == "__main__":
    main()
