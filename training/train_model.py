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


class GridSearchProgressCallback:
    """Custom callback to display intermediate GridSearchCV results."""
    
    def __init__(self):
        self.iteration = 0
    
    def __call__(self, cv_results):
        """Print intermediate CV results."""
        self.iteration += 1
        if hasattr(cv_results, 'cv_results_'):
            results = cv_results.cv_results_
            # Print results for the latest completed fit
            idx = len(results['params']) - 1
            if idx >= 0:
                print(f"\n[CV Result #{idx + 1}]")
                print(f"  Params: {results['params'][idx]}")
                print(f"  Mean F1-Weighted: {results['mean_test_score'][idx]:.4f} (+/- {results['std_test_score'][idx]:.4f})")

from src.config import (
    FEATURE_NAMES,
    FEATURE_NAMES_PATH,
    IMAGE_EXTENSIONS,
    METRICS_PATH,
    POSE_FOLDER_MAPPING,
)
from src.feature_extractor import construct_feature_vector, extract_cv_features
from src.pose_detector import improve_lighting_bgr, resize_with_aspect_ratio


def _get_mp_pose():
    from mediapipe.python.solutions import pose

    return pose


mp_pose = _get_mp_pose()


def _save_preprocessing_images(
    output_dir: Path,
    step_images: Dict[str, np.ndarray],
    image_path: Path,
    status: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_image in output_dir.glob("*.jpg"):
        old_image.unlink()
    for step_name, step_image in step_images.items():
        cv2.imwrite(str(output_dir / f"{step_name}.jpg"), step_image)

    (output_dir / "summary.txt").write_text(
        "\n".join(
            [
                f"Source image: {image_path}",
                f"Status: {status}",
                "",
                "The numbered JPG files show the preprocessing pipeline in order.",
                "09_convex_hull_overlay.jpg shows the hull over the source image.",
                "10_convex_hull_mask_before_dilation.jpg is the raw filled hull.",
                "11_dilated_person_mask_25px.jpg is the hull after dilation.",
                "Stages 05-14 are the exact classical-CV stages used to calculate",
                "silhouette area, perimeter, and compactness.",
            ]
        ),
        encoding="utf-8",
    )


def extract_features_from_image(
    image_path: Path,
    pose_detector,
    output_debug_dir: Optional[Path] = None,
) -> Optional[Dict]:
    """Extract features and optionally save debug visualizations for each preprocessing step."""
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    step_images: Dict[str, np.ndarray] = {}
    step_images["01_original"] = image.copy()

    image = resize_with_aspect_ratio(image, max_width=960)
    step_images["02_resized"] = image.copy()

    step_images["03_lighting_preview"] = improve_lighting_bgr(image)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Convert back only for writing so image viewers display the RGB input correctly.
    step_images["04_mediapipe_rgb_input"] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    rgb.flags.writeable = False
    results = pose_detector.process(rgb)
    rgb.flags.writeable = True
    if not results.pose_landmarks:
        if output_debug_dir:
            _save_preprocessing_images(
                output_debug_dir,
                step_images,
                image_path,
                "No pose landmarks detected",
            )
        return None

    landmarks = results.pose_landmarks.landmark

    cv_features = extract_cv_features(image, landmarks, debug_images=step_images)

    height, width = image.shape[:2]
    annotated_image = image.copy()
    for landmark in landmarks:
        x = int(np.clip(landmark.x, 0.0, 1.0) * (width - 1))
        y = int(np.clip(landmark.y, 0.0, 1.0) * (height - 1))
        color = (0, 255, 0) if landmark.visibility > 0.5 else (0, 165, 255)
        radius = 5 if landmark.visibility > 0.5 else 3
        cv2.circle(annotated_image, (x, y), radius, color, -1)
    step_images["15_pose_landmarks"] = annotated_image

    features = construct_feature_vector(landmarks, cv_features, min_visibility=0.15)
    if features is None:
        if output_debug_dir:
            _save_preprocessing_images(
                output_debug_dir,
                step_images,
                image_path,
                "Pose detected, but required landmarks were not sufficiently visible",
            )
        return None

    visibilities = [lm.visibility for lm in landmarks if lm.visibility > 0]
    avg_confidence = float(np.mean(visibilities)) if visibilities else 0.0

    if output_debug_dir:
        _save_preprocessing_images(
            output_debug_dir,
            step_images,
            image_path,
            f"Success; average landmark confidence={avg_confidence:.3f}",
        )

    return {
        "features": features,
        "confidence": avg_confidence,
        "num_landmarks": len([lm for lm in landmarks if lm.visibility > 0])
    }


def _sample_indices(image_count: int, samples_per_class: int) -> set[int]:
    if image_count <= 0 or samples_per_class <= 0:
        return set()
    return set(
        np.linspace(
            0,
            image_count - 1,
            min(samples_per_class, image_count),
            dtype=int,
        ).tolist()
    )


def build_feature_dataset(
    dataset_path: Path,
    csv_path: Path,
    show_samples: bool = True,
    samples_per_class: int = 3,
    preprocessing_output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, float | str]] = []
    debug_output_dir = preprocessing_output_dir or csv_path.parent / "preprocessing_samples"
    if show_samples:
        debug_output_dir.mkdir(parents=True, exist_ok=True)

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as pose_detector:
        folders = [folder for folder in dataset_path.iterdir() if folder.is_dir()]
        folder_count = 0
        total_folders = len(folders)
        
        print(f"\n{'='*70}")
        print(f"FEATURE EXTRACTION & IMAGE PREPROCESSING STARTING")
        print(f"Total folders: {total_folders}")
        print(f"Debug output directory: {debug_output_dir}")
        print(f"{'='*70}")
        
        for folder in folders:
            folder_count += 1
            folder_name = folder.name.lower()
            if folder_name not in POSE_FOLDER_MAPPING:
                print(f"⚠️  Skipping unknown folder: {folder.name}")
                continue

            pose_class = POSE_FOLDER_MAPPING[folder_name]
            image_files = sorted([path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS])
            print(f"\n[{folder_count}/{total_folders}] Processing {pose_class}: {len(image_files)} images")
            print(f"{'─'*70}")

            success_count = 0
            failed_count = 0
            confidence_scores = []
            landmark_counts = []
            
            sample_indices = _sample_indices(len(image_files), samples_per_class)
            
            for idx, image_file in enumerate(tqdm(image_files, desc=f"Preprocessing {pose_class}")):
                is_sample = show_samples and idx in sample_indices
                sample_dir = None
                if is_sample:
                    sample_dir = debug_output_dir / pose_class / f"{idx:03d}_{image_file.stem}"
                result = extract_features_from_image(image_file, pose_detector, sample_dir)
                
                if result is None:
                    failed_count += 1
                    if is_sample:
                        print(f"  ❌ Sample Image #{idx}: No pose detected - {image_file.name}")
                    continue

                features = result["features"]
                confidence = result["confidence"]
                num_landmarks = result["num_landmarks"]
                
                confidence_scores.append(confidence)
                landmark_counts.append(num_landmarks)
                
                if is_sample:
                    print(f"\n  ✅ Sample Image #{idx}: {image_file.name}")
                    print(f"     └─ Detected {num_landmarks} landmarks | Confidence: {confidence:.3f}")
                    print(f"     └─ Preprocessing steps saved:")
                    if sample_dir and sample_dir.exists():
                        steps = sorted([f.stem for f in sample_dir.glob("*.jpg")])
                        for step in steps:
                            print(f"        ├─ {step}.jpg")

                row = {name: value for name, value in zip(FEATURE_NAMES, features)}
                row["pose_class"] = pose_class
                row["source_image"] = str(image_file)
                row["detection_confidence"] = confidence
                rows.append(row)
                success_count += 1

            # Print preprocessing statistics for this pose class
            success_rate = (success_count / len(image_files) * 100) if image_files else 0
            avg_confidence = float(np.mean(confidence_scores)) if confidence_scores else 0.0
            avg_landmarks = float(np.mean(landmark_counts)) if landmark_counts else 0.0
            
            print(f"\n{'─'*70}")
            print(f"{pose_class} Preprocessing Summary:")
            print(f"  ✓ Successful: {success_count}/{len(image_files)} ({success_rate:.1f}%)")
            print(f"  ❌ Failed: {failed_count}")
            print(f"  📊 Avg Detection Confidence: {avg_confidence:.3f}")
            print(f"  📍 Avg Landmarks Detected: {avg_landmarks:.1f}")
            if show_samples:
                print(f"  🖼️  Sample preprocessing steps saved to: {debug_output_dir}")

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    
    print(f"\n{'='*70}")
    print(f"FEATURE EXTRACTION & PREPROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Saved feature CSV: {csv_path}")
    print(f"Dataset shape: {df.shape}")
    if not df.empty:
        print(f"\nClass distribution:")
        class_dist = df["pose_class"].value_counts()
        for pose_class, count in class_dist.items():
            print(f"  {pose_class}: {count}")
        
        # Show overall preprocessing statistics
        if "detection_confidence" in df.columns:
            print(f"\nOverall Detection Confidence:")
            print(f"  Mean: {df['detection_confidence'].mean():.3f}")
            print(f"  Min:  {df['detection_confidence'].min():.3f}")
            print(f"  Max:  {df['detection_confidence'].max():.3f}")
    print(f"{'='*70}\n")
    return df


def export_preprocessing_samples(
    dataset_path: Path,
    output_dir: Path,
    samples_per_class: int = 3,
) -> int:
    exported = 0
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as pose_detector:
        for folder in sorted(path for path in dataset_path.iterdir() if path.is_dir()):
            folder_name = folder.name.lower()
            if folder_name not in POSE_FOLDER_MAPPING:
                continue

            pose_class = POSE_FOLDER_MAPPING[folder_name]
            image_files = sorted(
                path for path in folder.rglob("*")
                if path.suffix.lower() in IMAGE_EXTENSIONS
            )
            for idx in sorted(_sample_indices(len(image_files), samples_per_class)):
                image_file = image_files[idx]
                sample_dir = output_dir / pose_class / f"{idx:03d}_{image_file.stem}"
                extract_features_from_image(image_file, pose_detector, sample_dir)
                exported += 1

    print(f"Exported preprocessing images for {exported} samples to: {output_dir}")
    return exported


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

    print(f"\n{'='*60}")
    print(f"MODEL TRAINING STARTING")
    print(f"{'='*60}")
    print(f"Total valid samples: {len(clean_df)}")
    print(f"Feature dimensions: {X.shape[1]}")
    print(f"Classes: {list(np.unique(y))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    
    print(f"\nData split:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Train/Test ratio: {len(X_train)/len(X_test):.2f}")

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, 16, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    total_param_combinations = np.prod([len(v) for v in param_grid.values()])
    print(f"\n{'='*60}")
    print(f"HYPERPARAMETER TUNING")
    print(f"{'='*60}")
    print(f"Total parameter combinations to test: {total_param_combinations}")
    print(f"Cross-validation folds: 5")
    print(f"Total CV fits: {total_param_combinations * 5}")

    base_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    min_class_count = int(pd.Series(y_train).value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise RuntimeError("Each pose class needs at least two training samples for stratified validation.")

    print(f"Stratified K-Fold splits: {n_splits}\n")

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=2,  # Increased verbosity to show intermediate results
    )
    
    print("Starting GridSearchCV...\n")
    grid_search.fit(X_train, y_train)

    print(f"\n{'='*60}")
    print(f"HYPERPARAMETER TUNING COMPLETE")
    print(f"{'='*60}")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score (F1-weighted): {grid_search.best_score_:.4f}")
    
    # Print top 3 parameter combinations
    cv_results = grid_search.cv_results_
    best_indices = np.argsort(cv_results['mean_test_score'])[-3:][::-1]
    print(f"\nTop 3 parameter combinations:")
    for rank, idx in enumerate(best_indices, 1):
        print(f"  #{rank}: {cv_results['params'][idx]}")
        print(f"       Mean F1: {cv_results['mean_test_score'][idx]:.4f} (+/- {cv_results['std_test_score'][idx]:.4f})")

    print(f"\n{'='*60}")
    print(f"TRAINING FINAL MODEL")
    print(f"{'='*60}")
    best_model = RandomForestClassifier(
        **grid_search.best_params_,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    best_model.fit(X_train, y_train)
    
    print("Final model training complete.")
    print(f"Making predictions on test set ({len(X_test)} samples)...")
    y_pred = best_model.predict(X_test)

    feature_importance = {
        name: float(value)
        for name, value in sorted(
            zip(FEATURE_NAMES, best_model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    # Calculate all metrics
    accuracy = float(accuracy_score(y_test, y_pred))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
    precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    
    print(f"\n{'='*60}")
    print(f"FINAL MODEL PERFORMANCE ON TEST SET")
    print(f"{'='*60}")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"F1-Weighted:       {f1_weighted:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    
    # Per-class metrics
    print(f"\nPer-class metrics:")
    per_class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    for class_name in np.unique(y_test):
        if class_name in per_class_report:
            metrics_dict = per_class_report[class_name]
            print(f"  {class_name}:")
            print(f"    Precision: {metrics_dict['precision']:.4f}, Recall: {metrics_dict['recall']:.4f}, F1: {metrics_dict['f1-score']:.4f}")
    
    # Feature importance
    print(f"\nTop 10 most important features:")
    for rank, (name, importance) in enumerate(list(feature_importance.items())[:10], 1):
        print(f"  {rank}. {name}: {importance:.4f}")

    metrics = {
        "best_params": grid_search.best_params_,
        "best_cv_f1_weighted": float(grid_search.best_score_),
        "accuracy": accuracy,
        "f1_weighted": f1_weighted,
        "precision_weighted": precision,
        "recall_weighted": recall,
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

    print(f"\n{'='*60}")
    print(f"MODEL SAVED")
    print(f"{'='*60}")
    print(f"Model file:        {output_model_path}")
    print(f"Metrics file:      {metrics_json_path}")
    print(f"{'='*60}\n")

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
    parser.add_argument(
        "--preprocessing-output",
        default=str(ROOT / "training" / "preprocessing_samples"),
        help="Directory for intermediate preprocessing images.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=3,
        help="Number of evenly spaced preprocessing examples to export per class.",
    )
    parser.add_argument(
        "--preprocessing-only",
        action="store_true",
        help="Export intermediate images and exit without building the CSV or training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    csv_path = Path(args.csv)
    model_path = Path(args.model)
    preprocessing_output_dir = Path(args.preprocessing_output)

    if args.preprocessing_only:
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")
        export_preprocessing_samples(
            dataset_path,
            preprocessing_output_dir,
            samples_per_class=max(0, args.samples_per_class),
        )
        return

    if args.use_existing_csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")
        df = build_feature_dataset(
            dataset_path,
            csv_path,
            samples_per_class=max(0, args.samples_per_class),
            preprocessing_output_dir=preprocessing_output_dir,
        )

    train_model(df, model_path)


if __name__ == "__main__":
    main()
