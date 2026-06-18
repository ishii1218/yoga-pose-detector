from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path(__file__).resolve().parent
FIGURE_DIR = PAPER_DIR / "figures"
ASSET_DIR = PAPER_DIR / "assets"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "blue": "#1f4e79",
    "light_blue": "#d9eaf7",
    "orange": "#d97904",
    "light_orange": "#fbe7cc",
    "green": "#2f6b3c",
    "light_green": "#dcebdc",
    "red": "#a33a3a",
    "gray": "#5f6670",
    "light_gray": "#eef0f2",
}


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def find_successful_sample() -> Path:
    root = ASSET_DIR / "preprocessing"
    preferred = list((root / "Goddess").rglob("summary.txt"))
    candidates = preferred + list(root.rglob("summary.txt"))
    for summary in candidates:
        if "Status: Success" in summary.read_text(encoding="utf-8"):
            return summary.parent
    raise RuntimeError("No successful preprocessing sample was found.")


def preprocessing_montage() -> None:
    sample = find_successful_sample()
    stages = [
        ("01_original.jpg", "Original"),
        ("05_grayscale.jpg", "Grayscale"),
        ("06_clahe.jpg", "CLAHE"),
        ("08_canny_edges.jpg", "Canny edges"),
        ("09_convex_hull_overlay.jpg", "Convex-hull overlay"),
        ("10_convex_hull_mask_before_dilation.jpg", "Raw hull mask"),
        ("11_dilated_person_mask_25px.jpg", "Dilated mask (35 px)"),
        ("12_edges_inside_dilated_mask.jpg", "Masked edges"),
        ("14_selected_contour.jpg", "Selected contour"),
        ("15_pose_landmarks.jpg", "Pose landmarks"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.2))
    for index, (filename, title) in enumerate(stages):
        ax = axes.flat[index]
        ax.imshow(read_rgb(sample / filename))
        ax.set_title(f"({chr(97 + index)}) {title}", fontsize=10, pad=5)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.04, hspace=0.17)
    fig.savefig(FIGURE_DIR / "preprocessing_pipeline.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 4.7))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 5)
    ax.axis("off")

    boxes = [
        (0.25, 3.15, 2.2, 1.15, "RGB input", "Image, video, or webcam", COLORS["light_gray"], COLORS["gray"]),
        (3.0, 3.15, 2.2, 1.15, "MediaPipe Pose", "33 landmarks + visibility", COLORS["light_blue"], COLORS["blue"]),
        (5.75, 3.15, 2.4, 1.15, "Interpretable features", "8 angles + 5 distances\n+ 3 shape descriptors", COLORS["light_green"], COLORS["green"]),
        (8.7, 3.15, 2.2, 1.15, "Random Forest", "Class probabilities\nand margin rejection", COLORS["light_orange"], COLORS["orange"]),
        (11.45, 3.15, 2.25, 1.15, "Temporal filtering", "Feature EMA + 5-frame\nprobability average", COLORS["light_blue"], COLORS["blue"]),
        (13.95, 3.15, 1.3, 1.15, "Output", "Pose +\nconfidence", COLORS["light_green"], COLORS["green"]),
        (3.0, 0.65, 2.2, 1.2, "Landmark hull", "Raw hull + 25 px dilation", COLORS["light_orange"], COLORS["orange"]),
        (5.75, 0.65, 2.4, 1.2, "Masked CV branch", "CLAHE, Canny, morphology,\nlargest contour", COLORS["light_gray"], COLORS["gray"]),
        (8.7, 0.65, 2.2, 1.2, "Body motion", "Dense optical flow with\nglobal-motion subtraction", COLORS["light_blue"], COLORS["blue"]),
        (11.45, 0.65, 2.25, 1.2, "Analysis and feedback", "Quality rules, persistent\ncorrections, hold timing", COLORS["light_green"], COLORS["green"]),
        (13.95, 0.65, 1.3, 1.2, "Session", "Stability +\nanalytics", COLORS["light_orange"], COLORS["orange"]),
    ]

    for x, y, width, height, title, subtitle, face, edge in boxes:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.025,rounding_size=0.08",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.5,
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height * 0.67, title, ha="center", va="center", fontsize=10.5, weight="bold")
        ax.text(x + width / 2, y + height * 0.32, subtitle, ha="center", va="center", fontsize=8.5)

    def arrow(start, end, color=COLORS["gray"]):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.35,
                color=color,
                connectionstyle="arc3,rad=0",
            )
        )

    arrow((2.45, 3.72), (3.0, 3.72))
    arrow((5.2, 3.72), (5.75, 3.72))
    arrow((8.15, 3.72), (8.7, 3.72))
    arrow((10.9, 3.72), (11.45, 3.72))
    arrow((13.7, 3.72), (13.95, 3.72))
    arrow((4.1, 3.15), (4.1, 1.85), COLORS["orange"])
    arrow((5.2, 1.25), (5.75, 1.25))
    arrow((8.15, 1.25), (8.7, 1.25))
    arrow((10.9, 1.25), (11.45, 1.25))
    arrow((13.7, 1.25), (13.95, 1.25))
    arrow((6.95, 1.85), (6.95, 3.15), COLORS["green"])
    arrow((12.55, 3.15), (12.55, 1.85), COLORS["blue"])

    ax.text(
        7.75,
        4.75,
        "Hybrid recognition and analysis pipeline",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        color=COLORS["blue"],
    )
    fig.savefig(FIGURE_DIR / "system_architecture.png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def results_figure() -> None:
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
    dataframe = pd.read_csv(ROOT / "training" / "pose_samples.csv")

    labels = metrics["classes"]
    raw_counts = np.array([196, 199, 197, 198, 198])
    accepted_counts = np.array([int((dataframe["pose_class"] == label).sum()) for label in labels])
    confusion = np.asarray(metrics["confusion_matrix"])

    importance = list(metrics["feature_importance"].items())[:10]
    importance_names = [name.replace("_", " ") for name, _ in importance][::-1]
    importance_values = [value for _, value in importance][::-1]

    ablation_names = ["Shape only", "Hybrid (16)", "Geometry only"]
    ablation_scores = np.array([67.05, 97.16, 97.73])
    ci_low = np.array([59.80, 93.52, 94.30])
    ci_high = np.array([73.56, 98.78, 99.11])
    errors = np.vstack((ablation_scores - ci_low, ci_high - ablation_scores))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.3))

    x = np.arange(len(labels))
    axes[0, 0].bar(x - 0.18, raw_counts, width=0.36, color=COLORS["light_blue"], edgecolor=COLORS["blue"], label="Raw")
    axes[0, 0].bar(x + 0.18, accepted_counts, width=0.36, color=COLORS["green"], label="Accepted")
    axes[0, 0].set_xticks(x, ["Down", "Goddess", "Plank", "Tree", "Warrior II"])
    axes[0, 0].set_ylabel("Images")
    axes[0, 0].set_title("(a) Dataset acceptance after visibility filtering")
    axes[0, 0].legend(frameon=False, ncol=2)
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    image = axes[0, 1].imshow(confusion, cmap="Blues")
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            value = int(confusion[row, column])
            axes[0, 1].text(
                column,
                row,
                value,
                ha="center",
                va="center",
                color="white" if value > confusion.max() / 2 else "black",
                fontsize=10,
            )
    axes[0, 1].set_xticks(range(len(labels)), ["Down", "God.", "Plank", "Tree", "War."])
    axes[0, 1].set_yticks(range(len(labels)), ["Down", "God.", "Plank", "Tree", "War."])
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("True")
    axes[0, 1].set_title("(b) Held-out confusion matrix ($n=176$)")
    fig.colorbar(image, ax=axes[0, 1], fraction=0.045, pad=0.03)

    axes[1, 0].barh(importance_names, importance_values, color=COLORS["blue"])
    axes[1, 0].set_xlabel("Mean decrease in impurity")
    axes[1, 0].set_title("(c) Ten largest Random-Forest importances")
    axes[1, 0].spines[["top", "right"]].set_visible(False)
    axes[1, 0].tick_params(axis="y", labelsize=8.5)

    colors = [COLORS["gray"], COLORS["orange"], COLORS["green"]]
    axes[1, 1].bar(ablation_names, ablation_scores, yerr=errors, capsize=5, color=colors)
    axes[1, 1].set_ylim(50, 101)
    axes[1, 1].set_ylabel("Held-out accuracy (%)")
    axes[1, 1].set_title("(d) Feature ablation with 95% Wilson intervals")
    axes[1, 1].spines[["top", "right"]].set_visible(False)
    for index, value in enumerate(ablation_scores):
        axes[1, 1].text(index, value + 1.8, f"{value:.2f}", ha="center", fontsize=9)

    fig.tight_layout(pad=1.5)
    fig.savefig(FIGURE_DIR / "results_overview.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def application_frame() -> None:
    videos = sorted((ROOT / "outputs" / "processed_videos").glob("*.mp4"))
    if not videos:
        return
    capture = cv2.VideoCapture(str(videos[0]))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_count * 0.45)))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return
    height, width = frame.shape[:2]
    max_width = 1400
    if width > max_width:
        scale = max_width / width
        frame = cv2.resize(frame, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIGURE_DIR / "application_output.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    preprocessing_montage()
    architecture_figure()
    results_figure()
    application_frame()
    print(f"Figures written to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
