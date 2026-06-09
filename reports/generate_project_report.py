from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "yoga_pose_detector_project_report.pdf"

PAGE_SIZE = (8.27, 11.69)
NAVY = "#17324D"
BLUE = "#2C7FB8"
TEAL = "#28A6A6"
GREEN = "#45A049"
ORANGE = "#E68A2E"
RED = "#C94C4C"
LIGHT = "#F3F6F8"
MID = "#D5DEE5"
DARK = "#24313C"


def clean(text: str) -> str:
    return " ".join(text.strip().split())


def add_header(fig, title: str, section: str | None = None):
    fig.text(0.07, 0.955, title, fontsize=18, fontweight="bold", color=NAVY, va="top")
    if section:
        fig.text(0.93, 0.958, section, fontsize=8.5, color="#657785", va="top", ha="right")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.925, 0.925], color=TEAL, linewidth=2))


def add_footer(fig, page_number: int):
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.045, 0.045], color=MID, linewidth=0.8))
    fig.text(
        0.07,
        0.025,
        "Real-Time Yoga Pose Recognition and Correction - repository analysis dated 8 June 2026",
        fontsize=7.5,
        color="#657785",
    )
    fig.text(0.93, 0.025, str(page_number), fontsize=8, color="#657785", ha="right")


class Report:
    def __init__(self, output: Path):
        self.output = output
        self.pdf = PdfPages(output)
        self.page_number = 0

    def page(self, title: str, section: str | None = None):
        self.page_number += 1
        fig = plt.figure(figsize=PAGE_SIZE, facecolor="white")
        ax = fig.add_axes([0.07, 0.075, 0.86, 0.83])
        ax.set_axis_off()
        add_header(fig, title, section)
        add_footer(fig, self.page_number)
        return fig, ax

    def save(self, fig):
        self.pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    def close(self):
        metadata = self.pdf.infodict()
        metadata["Title"] = "Yoga Pose Detector - Detailed Project Report"
        metadata["Author"] = "Generated from repository evidence"
        metadata["Subject"] = "Computer vision, image processing, machine learning, results, and discussion"
        metadata["Keywords"] = "yoga pose, MediaPipe, BlazePose, Random Forest, OpenCV, posture feedback"
        self.pdf.close()


def paragraph(ax, text: str, y: float, width: int = 100, size: float = 10.2, color: str = DARK, gap: float = 0.018):
    lines = textwrap.wrap(clean(text), width=width)
    line_height = 0.027 if size >= 10 else 0.024
    ax.text(0.0, y, "\n".join(lines), fontsize=size, color=color, va="top", linespacing=1.35)
    return y - line_height * len(lines) - gap


def heading(ax, text: str, y: float, size: float = 13):
    ax.text(0.0, y, text, fontsize=size, fontweight="bold", color=BLUE, va="top")
    return y - 0.047


def bullets(ax, items: list[str], y: float, width: int = 93, size: float = 9.7):
    for item in items:
        lines = textwrap.wrap(clean(item), width=width)
        ax.text(0.012, y, u"\u2022", fontsize=size + 1, color=TEAL, va="top")
        ax.text(0.042, y, "\n".join(lines), fontsize=size, color=DARK, va="top", linespacing=1.3)
        y -= 0.025 * len(lines) + 0.014
    return y


def callout(ax, title: str, text: str, y: float, height: float = 0.13, color: str = ORANGE):
    box = FancyBboxPatch(
        (0.0, y - height),
        1.0,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.2,
        edgecolor=color,
        facecolor="#FFF9F1",
    )
    ax.add_patch(box)
    ax.text(0.022, y - 0.025, title, fontsize=10.8, fontweight="bold", color=color, va="top")
    wrapped = textwrap.wrap(clean(text), width=100)
    ax.text(0.022, y - 0.058, "\n".join(wrapped), fontsize=9.3, color=DARK, va="top", linespacing=1.3)
    return y - height - 0.03


def simple_table(ax, columns: list[str], rows: list[list[str]], y: float, col_widths: list[float] | None = None, font_size=8.4):
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0.0, y - (0.055 * (len(rows) + 1)), 1.0, 0.055 * (len(rows) + 1)],
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor(LIGHT if row % 2 else "#E9EFF3")
            cell.get_text().set_color(DARK)
        cell.PAD = 0.025
    return y - (0.055 * (len(rows) + 1)) - 0.025


def title_page(report: Report):
    report.page_number += 1
    fig = plt.figure(figsize=PAGE_SIZE, facecolor=NAVY)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.07, 0.1), 0.86, 0.8, boxstyle="round,pad=0.02", facecolor="white", edgecolor="none"))
    ax.text(0.12, 0.80, "DETAILED PROJECT REPORT", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(0.12, 0.715, "Real-Time Yoga Pose\nRecognition and Correction", fontsize=28, color=NAVY, fontweight="bold", va="top")
    ax.text(
        0.12,
        0.55,
        "Repository-wide analysis of the problem, literature, data, methodology,\ncomputer vision and image processing, results, novelty, and conclusion.",
        fontsize=11,
        color=DARK,
        va="top",
        linespacing=1.5,
    )
    ax.add_patch(FancyBboxPatch((0.12, 0.35), 0.76, 0.12, boxstyle="round,pad=0.015", facecolor=LIGHT, edgecolor=MID))
    ax.text(0.15, 0.43, "Scope", fontsize=10, color=BLUE, fontweight="bold")
    ax.text(
        0.15,
        0.395,
        "5 pose classes | 988 local images | MediaPipe Pose | 16 engineered features |\nRandom Forest | image, video, and webcam modes | rule-based corrective feedback",
        fontsize=9.5,
        color=DARK,
        va="top",
        linespacing=1.4,
    )
    ax.text(0.12, 0.20, "Prepared from the code and artifacts in the repository", fontsize=10, color="#657785")
    ax.text(0.12, 0.165, "Analysis date: 8 June 2026", fontsize=9.5, color="#657785")
    report.pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def architecture_page(report: Report):
    fig, ax = report.page("System Architecture", "Methodology")
    boxes = [
        (0.02, 0.72, 0.18, 0.13, "Input", "Image upload\nVideo file\nWebcam stream"),
        (0.27, 0.72, 0.20, 0.13, "Preprocessing", "Resize to <= 960 px\nOptional Y equalization\nBGR to RGB"),
        (0.54, 0.72, 0.18, 0.13, "Pose", "MediaPipe Pose\n33 landmarks\nVisibility filter"),
        (0.79, 0.72, 0.19, 0.13, "Features", "8 joint angles\n5 normalized distances\n3 contour features"),
        (0.19, 0.42, 0.23, 0.13, "Classification", "Random Forest\nClass probabilities\n40% display threshold"),
        (0.55, 0.42, 0.25, 0.13, "Feedback", "Pose-specific angle rules\nSafety guidance\nBad-joint highlighting"),
        (0.34, 0.14, 0.32, 0.13, "Output", "Skeleton + pose + confidence + FPS\nProcessed video and dominant pose\nStreamlit dashboard"),
    ]
    for x, y, w, h, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", facecolor=LIGHT, edgecolor=BLUE, linewidth=1.4))
        ax.text(x + 0.015, y + h - 0.028, title, fontsize=10, fontweight="bold", color=NAVY, va="top")
        ax.text(x + 0.015, y + h - 0.06, body, fontsize=8.4, color=DARK, va="top", linespacing=1.35)
    arrows = [
        ((0.20, 0.785), (0.27, 0.785)),
        ((0.47, 0.785), (0.54, 0.785)),
        ((0.72, 0.785), (0.79, 0.785)),
        ((0.87, 0.72), (0.40, 0.55)),
        ((0.42, 0.485), (0.55, 0.485)),
        ((0.675, 0.42), (0.50, 0.27)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color=TEAL))
    ax.text(
        0.0,
        0.04,
        "The same RealTimePoseAnalyzer class is reused by still-image, uploaded-video, and webcam workflows. "
        "This keeps feature extraction and feedback behavior broadly consistent across input modes.",
        fontsize=9.3,
        color="#52636F",
        va="bottom",
        wrap=True,
    )
    report.save(fig)


def dataset_charts(report: Report):
    raw = {"Downdog": 196, "Goddess": 199, "Plank": 197, "Tree": 198, "Warrior II": 198}
    valid = {"Downdog": 138, "Goddess": 195, "Plank": 156, "Tree": 195, "Warrior II": 196}
    classes = list(raw)
    fig, ax = report.page("Data Acquisition and Dataset Audit", "Data Acquisition")
    chart = fig.add_axes([0.11, 0.47, 0.78, 0.37])
    x = np.arange(len(classes))
    chart.bar(x - 0.18, [raw[c] for c in classes], 0.36, label="Local images", color=BLUE)
    chart.bar(x + 0.18, [valid[c] for c in classes], 0.36, label="Landmark-valid CSV rows", color=TEAL)
    chart.set_xticks(x, ["Downdog", "Goddess", "Plank", "Tree", "Warrior II"], rotation=15)
    chart.set_ylabel("Number of samples")
    chart.set_title("Raw local images versus accepted pose samples")
    chart.grid(axis="y", alpha=0.2)
    chart.legend(frameon=False, loc="lower right")
    chart.spines[["top", "right"]].set_visible(False)
    y = 0.39
    y = paragraph(
        ax,
        "The repository contains 988 RGB JPEG images: 196 Downdog, 199 Goddess, 197 Plank, 198 Tree, and 198 Warrior II. "
        "Image widths range from 96 to 320 pixels and heights from 127 to 240 pixels. The README identifies the source as "
        "the Kaggle Yoga Poses Dataset by Niharika Pandit, whose images were collected from Bing and may contain noise, "
        "watermarks, text, varied viewpoints, and inconsistent backgrounds.",
        y,
    )
    y = callout(
        ax,
        "Acceptance bias",
        "The stored 16-feature CSV contains 880 accepted samples (89.1% overall). Acceptance is uneven: Downdog 70.4%, "
        "Plank 79.2%, Goddess 98.0%, Tree 98.5%, and Warrior II 99.0%. MediaPipe visibility filtering therefore changes "
        "the class distribution and disproportionately removes horizontal or self-occluding poses.",
        y,
        height=0.145,
        color=RED,
    )
    report.save(fig)


def confusion_page(report: Report, title: str, matrix: list[list[int]], subtitle: str, note: str, cmap: str):
    labels = ["Downdog", "Goddess", "Plank", "Tree", "Warrior II"]
    fig, ax = report.page(title, "Results and Discussion")
    chart = fig.add_axes([0.16, 0.39, 0.68, 0.48])
    arr = np.asarray(matrix)
    im = chart.imshow(arr, cmap=cmap)
    chart.set_xticks(range(5), labels, rotation=30, ha="right")
    chart.set_yticks(range(5), labels)
    chart.set_xlabel("Predicted class")
    chart.set_ylabel("True class")
    chart.set_title(subtitle, fontsize=11)
    for i in range(5):
        for j in range(5):
            chart.text(j, i, str(arr[i, j]), ha="center", va="center", color="white" if arr[i, j] > arr.max() * 0.55 else DARK)
    fig.colorbar(im, ax=chart, fraction=0.046, pad=0.04)
    paragraph(ax, note, 0.28, width=102, size=9.7)
    report.save(fig)


def feature_importance_page(report: Report):
    names = [
        "left elbow angle",
        "right elbow angle",
        "left shoulder angle",
        "right shoulder angle",
        "left hip angle",
        "right hip angle",
        "left knee angle",
        "right knee angle",
        "stance width / body scale",
        "left hip-knee / scale",
        "right hip-knee / scale",
        "left ankle-right knee / scale",
        "right ankle-left knee / scale",
        "contour area",
        "contour perimeter",
        "contour compactness",
    ]
    values = np.array(
        [0.020375, 0.012637, 0.073616, 0.094667, 0.106977, 0.079340, 0.119467, 0.105026,
         0.094772, 0.067549, 0.065755, 0.059256, 0.084974, 0.005305, 0.005047, 0.005236]
    )
    order = np.argsort(values)
    fig, ax = report.page("Feature Importance", "Results and Discussion")
    chart = fig.add_axes([0.30, 0.27, 0.61, 0.61])
    colors = [ORANGE if i >= 13 else BLUE for i in order]
    chart.barh(np.array(names)[order], values[order], color=colors)
    chart.set_xlabel("Impurity-based feature importance")
    chart.grid(axis="x", alpha=0.2)
    chart.spines[["top", "right"]].set_visible(False)
    paragraph(
        ax,
        "Knee angles, hip angles, shoulder angles, and normalized stance width dominate the current forest. The three "
        "contour features collectively account for about 1.6% of impurity-based importance. This is evidence that the classifier "
        "mostly relies on skeletal geometry, although impurity importance is not a causal measure and can distribute "
        "credit unevenly among correlated features.",
        0.19,
        width=103,
        size=9.5,
    )
    report.save(fig)


def generate():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report = Report(OUTPUT)
    title_page(report)

    fig, ax = report.page("Executive Summary", "Overview")
    y = 0.87
    y = paragraph(
        ax,
        "This project is a desktop/browser-based computer-vision application that recognizes five yoga poses from "
        "images, uploaded videos, or a live webcam. It estimates a single person's body landmarks using MediaPipe Pose, "
        "converts selected landmarks into interpretable geometric and contour features, classifies the pose with a "
        "Random Forest, and applies pose-specific rules to generate corrective feedback.",
        y,
    )
    y = heading(ax, "What the project currently does", y)
    y = bullets(
        ax,
        [
            "Recognizes Downdog, Goddess, Plank, Tree, and Warrior II.",
            "Draws the MediaPipe skeleton and displays class confidence and processing FPS.",
            "Highlights joints associated with failed posture rules and returns short correction messages.",
            "Processes complete videos frame by frame, counts detected poses, and exports an annotated MP4.",
            "Presents saved model metrics and a confusion matrix in a Streamlit user interface.",
        ],
        y,
    )
    y = callout(
        ax,
        "Central audit finding",
        "The updated model, feature_names.pkl, pose_samples.csv, metrics.pkl, and metrics.json now agree on the same "
        "16-feature pipeline. The reported 97.73% held-out accuracy, 97.72% weighted F1, and confusion matrix were "
        "independently reproduced from the saved model and the deterministic 80/20 split. The earlier artifact mismatch "
        "has been resolved.",
        y,
        height=0.17,
        color=RED,
    )
    y = heading(ax, "Overall assessment", y)
    paragraph(
        ax,
        "The architecture is understandable, lightweight, and suitable for a student computer-vision project. Its strongest "
        "design choice is the use of explicit body geometry, which supports explainable feedback. The regenerated artifacts "
        "are internally consistent. The main remaining scientific limitations are the random image-level split, lack of an "
        "independent participant test, and correction thresholds that have not been clinically or instructor validated.",
        y,
    )
    report.save(fig)

    fig, ax = report.page("Project Problem", "Project Problem")
    y = 0.87
    y = heading(ax, "Problem statement", y)
    y = paragraph(
        ax,
        "People practicing yoga without an instructor may struggle to identify the pose they are performing and may not "
        "notice unsafe or ineffective joint alignment. The project attempts to provide immediate visual and textual guidance "
        "from an ordinary RGB camera, without wearable sensors or specialist depth hardware.",
        y,
    )
    y = heading(ax, "Inputs and outputs", y)
    y = bullets(
        ax,
        [
            "Input: one RGB image, a decoded video stream, or webcam frames containing one visible person.",
            "Intermediate representation: MediaPipe's normalized x, y, z coordinates and landmark visibility values.",
            "Classification output: one of five pose labels plus Random Forest class probabilities.",
            "Coaching output: threshold-based feedback for elbows, shoulders, hips, knees, ankles, and stance.",
            "Visual output: body skeleton, red markers for problematic joints, confidence, FPS, and annotated video.",
        ],
        y,
    )
    y = heading(ax, "Functional objectives", y)
    y = bullets(
        ax,
        [
            "Operate fast enough for interactive webcam use.",
            "Reduce sensitivity to camera distance through body-scale normalization.",
            "Reject frames in which important joints are insufficiently visible.",
            "Support multiple media modes through one reusable analysis pipeline.",
            "Make the decision process more interpretable than a direct black-box image classifier.",
        ],
        y,
    )
    y = heading(ax, "Scope boundaries", y)
    paragraph(
        ax,
        "This is pose recognition and heuristic posture feedback, not medical diagnosis, rehabilitation assessment, or a "
        "replacement for qualified yoga instruction. It is designed for a single person and five static pose categories. "
        "It does not model pose transitions, breathing, balance stability, pain, individual anatomy, or multiple people.",
        y,
    )
    report.save(fig)

    fig, ax = report.page("Literature Review: Existing Methodologies", "Literature Review")
    y = 0.87
    y = heading(ax, "1. Direct RGB image classification", y)
    y = paragraph(
        ax,
        "A common approach trains convolutional neural networks such as ResNet, DenseNet, or MobileNet directly on pose "
        "images. Yoga-82 formalized fine-grained hierarchical yoga classification with 82 classes and showed why viewpoint, "
        "occlusion, and visually similar poses make the problem harder than ordinary image classification. Direct CNNs can "
        "learn appearance and context, but require more data and may learn backgrounds, clothing, or watermarks.",
        y,
    )
    y = heading(ax, "2. Keypoint or skeleton-based recognition", y)
    y = paragraph(
        ax,
        "Pose estimators first localize anatomical landmarks, then classify a compact skeleton representation. MediaPipe "
        "and BlazePose are attractive for fitness applications because they estimate 33 body landmarks in real time from a "
        "single RGB stream. Skeleton features reduce background dependence and can be normalized for body size.",
        y,
    )
    y = heading(ax, "3. Angle-based machine learning", y)
    y = paragraph(
        ax,
        "Published yoga systems compute joint angles and train conventional classifiers such as Random Forest, extremely "
        "randomized trees, support-vector machines, or small neural networks. Borthakur et al. reported that angle features "
        "with extremely randomized trees performed strongly in their experimental setting. This repository follows the same "
        "general family but combines eight 3D angles with five normalized distances.",
        y,
    )
    y = heading(ax, "4. Rule-based correction and pose grading", y)
    y = paragraph(
        ax,
        "Correction systems compare observed angles or skeleton embeddings with expected pose configurations. Simple angle "
        "rules are interpretable and computationally cheap; learned grading or contrastive skeleton representations can "
        "handle greater variation but require expert-scored examples. This project uses manually selected threshold ranges.",
        y,
    )
    y = heading(ax, "5. Temporal and multi-person methods", y)
    paragraph(
        ax,
        "More advanced work uses recurrent, temporal convolution, transformer, or two-stream networks to model movement "
        "across frames, and some systems support multiple people. The present project instead performs frame-level static "
        "classification with a five-frame majority window, prioritizing simplicity and low latency over motion modeling.",
        y,
    )
    report.save(fig)

    fig, ax = report.page("Literature Positioning", "Literature Review")
    y = 0.87
    rows = [
        ["Direct CNN", "Raw RGB image", "Appearance-rich; scalable", "Data hungry; background bias"],
        ["Pose landmarks + ML", "Keypoint geometry", "Compact; interpretable", "Depends on landmark quality"],
        ["Template/angle rules", "Joint deviations", "Immediate explainable feedback", "Thresholds may not generalize"],
        ["Temporal model", "Frame sequences", "Captures transitions and motion", "Higher data and compute cost"],
        ["Wearable sensors", "IMU/orientation signals", "Works without camera visibility", "Requires extra hardware"],
        ["This project", "Landmarks + contour + RF + rules", "Lightweight end-to-end app", "Only 5 poses; image-level split"],
    ]
    y = simple_table(ax, ["Method", "Representation", "Strength", "Limitation"], rows, y, [0.18, 0.22, 0.29, 0.31], 8.0)
    y = heading(ax, "Why this methodology is reasonable", y)
    y = bullets(
        ax,
        [
            "The local dataset is small, making a compact feature model less likely to overfit appearance than a large CNN trained from scratch.",
            "Joint angles map naturally to yoga alignment instructions and can be inspected by developers and instructors.",
            "MediaPipe's pre-trained pose estimator transfers knowledge from a much larger body-pose training process.",
            "Random Forests model nonlinear interactions without requiring feature scaling or a large optimization pipeline.",
        ],
        y,
    )
    y = heading(ax, "Where it differs from stronger research systems", y)
    paragraph(
        ax,
        "The system does not use participant-independent evaluation, expert correctness labels, learned posture quality scores, "
        "temporal motion features, uncertainty calibration, or domain adaptation. Consequently, it should be described as a "
        "functional prototype for recognition and heuristic coaching rather than a validated digital yoga instructor.",
        y,
    )
    report.save(fig)

    dataset_charts(report)

    fig, ax = report.page("Data Preparation and Splitting", "Data Acquisition")
    y = 0.87
    y = heading(ax, "Repository data flow", y)
    y = bullets(
        ax,
        [
            "Folders are mapped case-insensitively to five display labels through POSE_FOLDER_MAPPING.",
            "OpenCV reads each supported image and converts BGR to RGB before MediaPipe inference.",
            "Images without pose landmarks or without all required visible joints are skipped.",
            "Accepted features, class label, and source path are saved to training/pose_samples.csv.",
            "The training function uses an 80/20 stratified random split with random_state=42.",
        ],
        y,
    )
    y = heading(ax, "Stored dataset facts", y)
    rows = [
        ["Raw local images", "988"],
        ["Stored CSV samples", "880"],
        ["CSV feature columns", "16 (current schema)"],
        ["Metadata columns", "pose_class, source_image"],
        ["Missing CSV values", "0"],
        ["Duplicate source paths", "0"],
        ["Reproducible test set", "176 samples"],
    ]
    y = simple_table(ax, ["Property", "Observed value"], rows, y, [0.55, 0.45], 8.8)
    y = heading(ax, "Important validity risks", y)
    y = bullets(
        ax,
        [
            "No subject identity is stored, so nearly identical images of the same person or source sequence may cross the random train/test split.",
            "The repository contains a reduced 988-image subset, but the exact filtering or sampling process is not documented.",
            "The original Kaggle data was web-scraped and may contain label noise, watermarks, text, duplicates, and copyright constraints.",
            "No augmentation is implemented. Lighting, camera angle, mirroring, cropping, and body-shape variation are handled only by the source data and feature design.",
            "Visibility filtering removes many Downdog and Plank images, creating selection bias toward easier examples.",
        ],
        y,
    )
    paragraph(
        ax,
        "For a defensible experiment, split by participant or source group before feature extraction, preserve a manifest with "
        "checksums and provenance, and keep a final untouched test set recorded in a model-version manifest.",
        y,
    )
    report.save(fig)

    architecture_page(report)

    fig, ax = report.page("Image Processing and Pose Estimation", "Methodology")
    y = 0.87
    y = heading(ax, "Runtime preprocessing", y)
    y = bullets(
        ax,
        [
            "Aspect-ratio resize: frames wider than 960 pixels are reduced with cv2.INTER_AREA.",
            "Optional illumination correction: convert BGR to YCrCb, globally equalize only the luminance Y channel, merge, and return to BGR.",
            "Color conversion: BGR to RGB is required because OpenCV and MediaPipe use different channel conventions.",
            "The RGB array is marked non-writeable during inference as a small processing optimization.",
        ],
        y,
    )
    y = heading(ax, "MediaPipe Pose configuration", y)
    rows = [
        ["Training images", "static_image_mode=True"],
        ["Video/webcam", "static_image_mode=False"],
        ["Model complexity", "1"],
        ["Landmark smoothing", "Enabled by default"],
        ["Detection confidence", "0.5"],
        ["Tracking confidence", "0.5"],
        ["Output used", "Normalized landmark x, y, z and visibility"],
    ]
    y = simple_table(ax, ["Setting", "Implementation"], rows, y, [0.42, 0.58], 8.6)
    y = heading(ax, "Landmarks actually used", y)
    y = paragraph(
        ax,
        "Although MediaPipe estimates 33 landmarks, feature engineering uses 12: left/right shoulders, elbows, wrists, hips, "
        "knees, and ankles. A frame is rejected when any required landmark falls below the visibility threshold. Training "
        "uses 0.15; ordinary construction defaults to 0.20.",
        y,
    )
    y = callout(
        ax,
        "Coordinate interpretation",
        "The code calls its angles '3D', but it uses MediaPipe normalized image landmarks, not pose_world_landmarks. The z value "
        "is depth-like and scaled similarly to image x, not a metric 3D coordinate in meters. Angles therefore contain useful "
        "perspective cues but are not camera-calibrated biomechanical angles.",
        y,
        height=0.14,
        color=ORANGE,
    )
    report.save(fig)

    fig, ax = report.page("Geometric Feature Engineering", "Methodology")
    y = 0.87
    y = heading(ax, "Eight joint angles", y)
    y = paragraph(
        ax,
        "For points A-B-C, the angle at B is computed from vectors BA and BC using the dot-product formula: "
        "theta = arccos((BA dot BC) / (||BA|| ||BC||)). The cosine is clipped to [-1, 1] for numerical stability and the "
        "result is converted to degrees.",
        y,
    )
    rows = [
        ["Elbows (2)", "shoulder - elbow - wrist"],
        ["Shoulders (2)", "elbow - shoulder - hip"],
        ["Hips (2)", "shoulder - hip - knee"],
        ["Knees (2)", "hip - knee - ankle"],
    ]
    y = simple_table(ax, ["Feature group", "Landmark triplet"], rows, y, [0.30, 0.70], 8.8)
    y = heading(ax, "Five normalized distances", y)
    y = paragraph(
        ax,
        "The body scale is max(shoulder width, hip width). Ankle stance width, each hip-to-knee distance, and each crossed "
        "ankle-to-opposite-knee distance are divided by this scale. This reduces sensitivity to camera distance and image size, "
        "although viewpoint and foreshortening remain.",
        y,
    )
    y = heading(ax, "Why these features separate the five poses", y)
    y = bullets(
        ax,
        [
            "Downdog: acute hip configuration with straighter arms and legs.",
            "Goddess: wide stance and bilateral knee flexion.",
            "Plank: near-linear hips and knees with a horizontal body.",
            "Tree: one straight standing leg and one bent leg crossing inward.",
            "Warrior II: wide stance, one bent knee, one straight leg, and extended arms.",
        ],
        y,
    )
    y = callout(
        ax,
        "Strength and limitation",
        "The features are compact and interpretable, but they omit torso orientation, shoulder/hip tilt, foot direction, "
        "left-right symmetry scores, landmark velocity, and explicit camera-view normalization. Several different postures "
        "can share similar local angles.",
        y,
        height=0.135,
        color=ORANGE,
    )
    report.save(fig)

    fig, ax = report.page("Classical Computer-Vision Features", "Methodology")
    y = 0.87
    steps = [
        ["1", "Grayscale", "cv2.cvtColor(BGR, GRAY)", "Discard color; retain intensity structure."],
        ["2", "CLAHE", "clipLimit=2.0, tiles=8x8", "Locally improve contrast for edge extraction."],
        ["3", "Gaussian blur", "5x5 kernel, sigma=0", "Suppress high-frequency noise before Canny."],
        ["4", "Canny edges", "thresholds 50 and 150", "Detect intensity discontinuities."],
        ["5", "Contours", "RETR_EXTERNAL, CHAIN_APPROX_SIMPLE", "Find external edge components."],
        ["6", "Largest contour", "max contour area", "Select one dominant shape candidate."],
        ["7", "Shape descriptors", "area, perimeter, perimeter^2/area", "Add size and compactness cues."],
    ]
    y = simple_table(ax, ["#", "Technique", "Parameters", "Purpose"], steps, y, [0.06, 0.19, 0.30, 0.45], 7.8)
    y = heading(ax, "Feature scaling", y)
    y = paragraph(
        ax,
        "Contour area is divided by 1000 and perimeter by 100; compactness is left unchanged. These are fixed numeric "
        "rescalings, not true resolution normalization. Because the current training images are small while runtime frames "
        "may be as wide as 960 pixels, contour features can shift substantially between training and deployment.",
        y,
    )
    y = callout(
        ax,
        "Technical caution",
        "The largest external Canny contour is not necessarily the person's silhouette. It can be a background edge, image "
        "border, mat, furniture, clothing boundary, or text. A segmentation mask from MediaPipe, foreground segmentation, or "
        "a contour constrained by the landmark bounding box would be more defensible.",
        y,
        height=0.145,
        color=RED,
    )
    report.save(fig)

    fig, ax = report.page("Model Training and Selection", "Methodology")
    y = 0.87
    y = heading(ax, "Training procedure in train_model.py", y)
    y = bullets(
        ax,
        [
            "Build X from FEATURE_NAMES and y from pose_class.",
            "Create an 80/20 stratified train/test split with random_state=42.",
            "Search Random Forest hyperparameters using five-fold shuffled StratifiedKFold.",
            "Optimize weighted F1, which accounts for class support.",
            "Refit a new RandomForestClassifier with the selected parameters on the training partition.",
            "Evaluate accuracy, weighted F1, weighted precision, weighted recall, class report, and confusion matrix.",
            "Serialize the model, feature names, pickle metrics, JSON metrics, and feature CSV.",
        ],
        y,
    )
    y = heading(ax, "Grid-search space", y)
    rows = [
        ["n_estimators", "100, 200"],
        ["max_depth", "8, 12, 16, None"],
        ["min_samples_split", "2, 5"],
        ["min_samples_leaf", "1, 2"],
        ["class_weight", "balanced"],
        ["Candidate combinations", "32"],
        ["Cross-validation fits", "160 plus final refit"],
    ]
    y = simple_table(ax, ["Parameter", "Values"], rows, y, [0.45, 0.55], 8.7)
    y = heading(ax, "Deployed model inspection", y)
    y = paragraph(
        ax,
        "The current yoga_rf_model.pkl contains 200 trees, max_depth=8, min_samples_split=2, min_samples_leaf=1, "
        "max_features='sqrt', random_state=42, and class_weight='balanced'. All fitted trees reached the configured "
        "maximum depth of 8.",
        y,
    )
    y = callout(
        ax,
        "Reproducibility status",
        "The deployed parameters match metrics.json, the model expects 16 inputs, feature_names.pkl contains the same "
        "16 ordered names, and pose_samples.csv contains all required numeric columns. The held-out metrics and confusion "
        "matrix reproduce exactly from random_state=42.",
        y,
        height=0.13,
        color=RED,
    )
    report.save(fig)

    feature_importance_page(report)

    fig, ax = report.page("Inference, Temporal Smoothing, and Feedback", "Methodology")
    y = 0.87
    y = heading(ax, "Per-frame inference", y)
    y = bullets(
        ax,
        [
            "The 16-value feature vector is reshaped to one sample and passed to predict_proba.",
            "The class with maximum probability is selected and its probability is shown as confidence.",
            "For video/webcam, the last five labels are reduced by majority vote; the last five confidences are simply averaged.",
            "Predictions below a 40% smoothed confidence threshold are hidden as low-confidence detections.",
            "FPS is calculated as the reciprocal of wall-clock time since the previous processed frame.",
        ],
        y,
    )
    y = heading(ax, "Rule-based posture correction", y)
    rows = [
        ["Warrior II", "Front knee 80-120; back knee >=160; elbows >=150"],
        ["Tree", "Standing leg >=165; foot kept away from knee joint"],
        ["Plank", "Hip 155-178; knees >=160; elbows >=150"],
        ["Downdog", "Hip 50-115; elbows >=150"],
        ["Goddess", "Average knee 70-140; normalized stance >=2.0"],
    ]
    y = simple_table(ax, ["Pose", "Main thresholds in degrees unless noted"], rows, y, [0.23, 0.77], 8.2)
    y = paragraph(
        ax,
        "Feedback messages are generated only after classification. Named bad joints are drawn as red circles over the "
        "MediaPipe skeleton. Confidence below 45% triggers a generic visibility message inside the feedback engine, although "
        "the analyzer's separate 40% gate means the two thresholds are not fully aligned.",
        y,
    )
    y = callout(
        ax,
        "Smoothing caveat",
        "The averaged confidence may mix probabilities belonging to different predicted classes, while the majority label is "
        "chosen separately. A better smoother would average the full probability vector per class and then select the maximum.",
        y,
        height=0.13,
        color=ORANGE,
    )
    report.save(fig)

    fig, ax = report.page("Application and Output Workflow", "Methodology")
    y = 0.87
    rows = [
        ["Upload Image", "PIL decode -> BGR -> static pose analysis -> annotated image and probability chart"],
        ["Upload Video", "Temporary input -> OpenCV frame loop -> MP4V writer -> dominant pose and frame counts"],
        ["Real-Time Webcam", "streamlit-webrtc -> asynchronous frame callback -> annotated WebRTC frames"],
        ["Model Info", "Load saved pickle metrics -> headline scores, classes, parameters, confusion matrix"],
    ]
    y = simple_table(ax, ["Mode", "Behavior"], rows, y, [0.22, 0.78], 8.4)
    y = heading(ax, "Visualization techniques", y)
    y = bullets(
        ax,
        [
            "MediaPipe POSE_CONNECTIONS and default landmark drawing styles produce the body skeleton.",
            "Incorrect joints are emphasized by filled red circles with white outlines.",
            "A black information panel contains pose name, confidence, FPS, and at most two feedback lines.",
            "No-pose frames receive a black warning banner asking the user to step back and face the camera.",
            "Streamlit displays class probabilities as a bar chart and video pose counts as a frame-count chart.",
        ],
        y,
    )
    y = heading(ax, "Generated repository outputs", y)
    y = paragraph(
        ax,
        "Two processed portrait videos are stored: 141 frames at 25 FPS (5.64 seconds) and 137 frames at 30 FPS "
        "(4.57 seconds), both at 1080 x 1920. The repository does not store their ground-truth labels or a quantitative "
        "video evaluation, so they demonstrate output generation rather than accuracy.",
        y,
    )
    y = heading(ax, "Software stack", y)
    paragraph(
        ax,
        "Python, OpenCV, MediaPipe 0.10.13, NumPy, pandas, scikit-learn, joblib, Pillow, Streamlit, streamlit-webrtc, "
        "PyAV, and tqdm. The application syntax-compiles successfully in the inspected environment.",
        y,
    )
    report.save(fig)

    verified_cm = [
        [28, 0, 0, 0, 0],
        [0, 38, 0, 0, 1],
        [1, 0, 30, 0, 0],
        [0, 0, 0, 39, 0],
        [0, 1, 0, 1, 37],
    ]
    confusion_page(
        report,
        "Verified Current Evaluation",
        verified_cm,
        "16-feature model: 176-sample held-out test set",
        "The current model reports and independently reproduces accuracy 0.9773, weighted F1 0.9772, weighted precision "
        "0.9775, weighted recall 0.9773, and cross-validated weighted F1 0.9614. Class F1 scores range from 0.9610 for "
        "Warrior II to 0.9873 for Tree. Only four of 176 held-out images are misclassified.",
        "Blues",
    )

    fig, ax = report.page("Metric and Artifact Verification", "Results and Discussion")
    y = 0.87
    rows = [
        ["Dataset schema", "880 x 18; 16 numeric features", "Pass"],
        ["Feature/model width", "Saved list, metrics, and model all use 16", "Pass"],
        ["Best parameters", "200 trees, depth 8, split 2, leaf 1", "Pass"],
        ["Held-out metrics", "Accuracy 0.9773; weighted F1 0.9772", "Pass"],
        ["Confusion matrix", "Exact match to metrics.json", "Pass"],
        ["Serialization", "Created with sklearn 1.9; inspected with 1.6.1", "Warning"],
    ]
    y = simple_table(ax, ["Check", "Observed value", "Status"], rows, y, [0.31, 0.52, 0.17], 7.8)
    y = heading(ax, "Per-class held-out performance", y)
    class_rows = [
        ["Downdog", "0.9655", "1.0000", "0.9825", "28"],
        ["Goddess", "0.9744", "0.9744", "0.9744", "39"],
        ["Plank", "1.0000", "0.9677", "0.9836", "31"],
        ["Tree", "0.9750", "1.0000", "0.9873", "39"],
        ["Warrior II", "0.9737", "0.9487", "0.9610", "39"],
    ]
    y = simple_table(ax, ["Class", "Precision", "Recall", "F1", "Support"], class_rows, y, [0.28, 0.18, 0.18, 0.18, 0.18], 8.1)
    report.save(fig)

    fig, ax = report.page("Results and Discussion", "Results and Discussion")
    y = 0.87
    y = heading(ax, "What can be concluded", y)
    y = bullets(
        ax,
        [
            "The current 16-feature model achieves 97.73% accuracy and 97.72% weighted F1 on the reproducible held-out partition.",
            "All model, feature, CSV, and metric artifacts now describe the same feature schema and training run.",
            "Tree has the highest class F1 at 98.73%; Warrior II has the lowest at 96.10%, which is still strong on this split.",
            "Landmark extraction is substantially less reliable for Downdog and Plank, matching published observations that unusual horizontal poses are harder for body-joint localization.",
            "The contour descriptors contribute little to the current forest and introduce resolution/background sensitivity.",
        ],
        y,
    )
    y = heading(ax, "How the score should be interpreted", y)
    y = bullets(
        ax,
        [
            "The metric is valid for the deterministic random image split represented by the current CSV and model.",
            "It is not yet evidence of participant-independent or real-world webcam generalization.",
            "Images from the same person, web source, or near-duplicate sequence may appear in both training and test partitions.",
            "Contour features are computed from unconstrained image edges and may differ strongly between dataset images and runtime frames.",
            "The repository still lacks a permanent manifest tying the model to a git commit, library versions, data hashes, and saved split indices.",
        ],
        y,
    )
    y = callout(
        ax,
        "Interpretation of confidence",
        "Random Forest predict_proba values are vote proportions or averaged tree probabilities. They are not automatically "
        "calibrated probabilities and must not be described as accuracy. The README correctly distinguishes live confidence "
        "from labelled-test accuracy.",
        y,
        height=0.14,
        color=ORANGE,
    )
    report.save(fig)

    fig, ax = report.page("Novelty and Project Contribution", "Novelty")
    y = 0.87
    y = heading(ax, "Practical novelty in this implementation", y)
    y = bullets(
        ax,
        [
            "A single reusable analyzer supports still images, uploaded videos, and a WebRTC webcam stream.",
            "The model combines human-pose geometry with three classical contour descriptors in one feature vector.",
            "Classification is connected to interpretable, pose-specific correction rules and visual bad-joint highlighting.",
            "Body-scale normalized distances help bridge different camera distances without explicit camera calibration.",
            "The UI exposes prediction probabilities, model metrics, dominant video pose, and downloadable annotated videos.",
        ],
        y,
    )
    y = heading(ax, "Academic novelty assessment", y)
    y = paragraph(
        ax,
        "MediaPipe landmarks, angle features, Random Forest classification, temporal majority voting, and rule-based posture "
        "correction are all established techniques. The project's contribution is primarily systems integration and "
        "application engineering rather than a new pose-estimation or machine-learning algorithm.",
        y,
    )
    y = heading(ax, "How to make a stronger novelty claim", y)
    y = bullets(
        ax,
        [
            "Replace unconstrained contours with a landmark-bounded or segmentation-based shape representation and quantify the improvement in an ablation study.",
            "Learn personalized safe ranges from instructor-labelled examples instead of fixed universal thresholds.",
            "Introduce viewpoint normalization or canonical skeleton alignment and compare it against the current geometry.",
            "Model temporal stability and transitions with probability-vector smoothing or a lightweight sequence classifier.",
            "Create an uncertainty-aware reject mechanism calibrated on unseen participants and camera environments.",
        ],
        y,
    )
    paragraph(
        ax,
        "A credible novelty section should be tied to controlled experiments: baseline, proposed change, identical data split, "
        "statistical comparison, latency, and failure analysis.",
        y,
    )
    report.save(fig)

    fig, ax = report.page("Limitations and Threats to Validity", "Discussion")
    y = 0.87
    rows = [
        ["Artifact integrity", "Artifacts are synchronized, but no persistent run manifest binds them to code and library versions."],
        ["Data split", "Random image split may leak subjects or near-duplicates."],
        ["Pose coverage", "Only five static poses; no transitions or sequences."],
        ["Single-person assumption", "MediaPipe Pose configuration does not handle multiple people."],
        ["View dependence", "Normalized image landmarks remain sensitive to camera angle and foreshortening."],
        ["Visibility bias", "Horizontal poses are rejected more often."],
        ["Contour validity", "Largest Canny contour is not guaranteed to be the body."],
        ["Feedback validity", "Thresholds are hand-written and not instructor or clinically validated."],
        ["Confidence", "Probabilities are uncalibrated and smoothing mixes class confidence values."],
        ["Performance evidence", "No measured webcam latency distribution or independent video accuracy."],
    ]
    y = simple_table(ax, ["Area", "Limitation"], rows, y, [0.27, 0.73], 7.8)
    y = heading(ax, "Safety and ethical considerations", y)
    y = bullets(
        ax,
        [
            "Incorrect coaching can encourage unsafe loading or joint alignment; feedback should include a non-medical disclaimer.",
            "Camera frames and uploaded videos may contain identifiable personal data; storage and retention behavior should be documented.",
            "Web-scraped training images may have licensing and consent constraints.",
            "Performance should be checked across body types, skin tones, clothing, mobility levels, assistive devices, backgrounds, and lighting.",
        ],
        y,
    )
    report.save(fig)

    fig, ax = report.page("Recommended Technical Improvements", "Discussion")
    y = 0.87
    y = heading(ax, "Priority 1: preserve experiment integrity", y)
    y = bullets(
        ax,
        [
            "Keep regenerating model, feature names, CSV, pickle metrics, and JSON metrics together in one training run.",
            "Write a manifest containing git commit, timestamp, feature count/order, model parameters, data hashes, split indices, library versions, and evaluation scores.",
            "Make YogaPosePredictor validate model.n_features_in_ against the loaded feature-name list before inference.",
            "Make the UI load metrics associated with the selected model rather than a single global metrics file.",
            "Pin scikit-learn to the training version or retrain in the deployment environment to avoid pickle-version warnings.",
        ],
        y,
    )
    y = heading(ax, "Priority 2: improve evaluation", y)
    y = bullets(
        ax,
        [
            "Use subject/source-group splits and preserve a final untouched test set.",
            "Report macro F1, per-class recall, balanced accuracy, calibration, reject-rate coverage, and inference latency.",
            "Evaluate still images and videos separately; include diverse real webcam users.",
            "Perform ablations for angles, normalized distances, contour features, lighting enhancement, and smoothing.",
        ],
        y,
    )
    y = heading(ax, "Priority 3: improve vision and feedback", y)
    y = bullets(
        ax,
        [
            "Use MediaPipe segmentation or a landmark-bounded crop for body-shape descriptors.",
            "Normalize skeleton translation, scale, orientation, and optional left-right mirroring.",
            "Average class probability vectors over time, then classify; consider hysteresis to prevent flicker.",
            "Calibrate probabilities and choose the rejection threshold on validation data.",
            "Validate correction rules with qualified instructors and account for individual mobility and safe variations.",
        ],
        y,
    )
    report.save(fig)

    fig, ax = report.page("Conclusion", "Conclusion")
    y = 0.87
    y = paragraph(
        ax,
        "The project demonstrates a complete computer-vision application: image acquisition, preprocessing, pose landmark "
        "detection, geometric and contour feature extraction, supervised classification, temporal smoothing, rule-based "
        "feedback, skeleton visualization, video export, and a Streamlit interface.",
        y,
    )
    y = paragraph(
        ax,
        "Its core computer-vision techniques are MediaPipe/BlazePose landmark estimation; BGR-RGB and YCrCb color conversion; "
        "aspect-ratio resizing; optional luminance histogram equalization; visibility filtering; 3D-like joint-angle geometry; "
        "Euclidean distance normalization; CLAHE; Gaussian smoothing; Canny edge detection; external contour extraction; "
        "area, perimeter, and compactness descriptors; and frame-level visual annotation.",
        y,
    )
    y = paragraph(
        ax,
        "The current 16-feature experiment reports 97.73% held-out accuracy, 97.72% weighted F1, 97.75% weighted precision, "
        "and 97.73% weighted recall. These values and the confusion matrix reproduce exactly from the saved model, CSV, and "
        "deterministic split. They are strong results for this repository dataset, but do not yet prove participant-independent "
        "or real-world webcam performance.",
        y,
    )
    y = heading(ax, "Final judgment", y)
    y = callout(
        ax,
        "A strong prototype with verified repository-level results",
        "The project has a clear educational architecture and several good engineering choices, especially interpretable "
        "geometry and reusable multimodal processing. The regenerated artifacts are now internally consistent. Evaluation "
        "on unseen participants and environments would make it a much more credible yoga recognition study. Instructor-validated feedback "
        "would be required before presenting it as a reliable posture-correction system.",
        y,
        height=0.17,
        color=TEAL,
    )
    y = heading(ax, "Suggested one-sentence project description", y)
    paragraph(
        ax,
        "A real-time, single-person yoga pose recognition prototype that combines MediaPipe body landmarks, engineered "
        "geometric and contour features, Random Forest classification, and rule-based visual posture feedback across image, "
        "video, and webcam inputs.",
        y,
    )
    report.save(fig)

    fig, ax = report.page("Repository Map", "Appendix")
    y = 0.87
    rows = [
        ["app.py", "Streamlit UI, mode selection, uploads, webcam, and metrics dashboard"],
        ["training/train_model.py", "Dataset extraction, split, grid search, evaluation, serialization"],
        ["src/config.py", "Paths, classes, supported extensions, 16-feature schema"],
        ["src/pose_detector.py", "Resize, lighting enhancement, MediaPipe construction and inference"],
        ["src/feature_extractor.py", "Angles, distances, visibility, CLAHE/Canny/contour features"],
        ["src/predictor.py", "Joblib model loading, prediction, confidence dictionary"],
        ["src/feedback_engine.py", "Pose-specific threshold rules and feedback messages"],
        ["src/drawing_utils.py", "Skeleton, bad-joint markers, label box, warning banner"],
        ["src/video_processor.py", "Frame processing, smoothing, thresholding, MP4 writing"],
        ["YogaPoses/", "988 local RGB images across five class folders"],
        ["training/pose_samples.csv", "880 rows with the current 16-feature extraction"],
        ["models/", "Random Forest, feature names, pickle metrics, and JSON metrics"],
        ["outputs/processed_videos/", "Two example annotated MP4 outputs"],
    ]
    simple_table(ax, ["Path", "Responsibility"], rows, y, [0.34, 0.66], 7.7)
    report.save(fig)

    fig, ax = report.page("References and Evidence", "References")
    y = 0.87
    refs = [
        "[1] Lugaresi et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172. https://arxiv.org/abs/1906.08172",
        "[2] Bazarevsky et al. (2020). BlazePose: On-device Real-time Body Pose Tracking. arXiv:2006.10204. https://arxiv.org/abs/2006.10204",
        "[3] Google AI Edge. Pose Landmark Detection Guide: 33 pose landmarks and image/video/live modes. https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker",
        "[4] Verma et al. (2020). Yoga-82: A New Dataset for Fine-grained Classification of Human Poses. CVPR Workshops. https://openaccess.thecvf.com/content_CVPRW_2020/html/w70/Verma_Yoga-82_A_New_Dataset_for_Fine-Grained_Classification_of_Human_Poses_CVPRW_2020_paper.html",
        "[5] Desai and Mewada (2023). A novel approach for yoga pose estimation based on in-depth analysis of human body joint detection accuracy. PeerJ Computer Science 9:e1152. https://doi.org/10.7717/peerj-cs.1152",
        "[6] Borthakur et al. (2023). Yoga Pose Estimation Using Angle-Based Feature Extraction. Healthcare 11(24):3133. https://doi.org/10.3390/healthcare11243133",
        "[7] Yoga Pose Estimation and Feedback Generation Using Deep Learning (2022). https://pmc.ncbi.nlm.nih.gov/articles/PMC8970937/",
        "[8] Breiman, L. (2001). Random Forests. Machine Learning 45, 5-32. https://doi.org/10.1023/A:1010933404324",
        "[9] Niharika Pandit. Yoga Poses Dataset, Kaggle. https://www.kaggle.com/datasets/niharika41298/yoga-poses-dataset",
        "[10] Repository evidence: source code, README, model files, metrics.json, pose_samples.csv, local image folders, and generated videos inspected on 8 June 2026.",
    ]
    for ref in refs:
        y = paragraph(ax, ref, y, width=105, size=8.5, gap=0.014)
    y = heading(ax, "Evidence classification used in this report", y, size=11.5)
    bullets(
        ax,
        [
            "Implemented behavior: verified directly from current source code.",
            "Artifact facts: measured from local files and serialized model metadata.",
            "Current performance: independently reproduced on the deterministic 176-image held-out partition.",
            "Artifact consistency: checked across model input width, feature names, CSV columns, parameters, and confusion matrix.",
            "Literature context: summarized from the cited primary papers, official documentation, and dataset page.",
        ],
        y,
        width=98,
        size=8.6,
    )
    report.save(fig)

    report.close()
    print(OUTPUT)


if __name__ == "__main__":
    generate()
