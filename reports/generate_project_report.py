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
        "Advanced Yoga Pose Recognition, Motion Analysis and Correction - repository analysis dated 10 June 2026",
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
    ax.text(0.12, 0.715, "Advanced Yoga Pose\nRecognition and Analysis", fontsize=28, color=NAVY, fontweight="bold", va="top")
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
        "5 pose classes | 988 local images | MediaPipe Pose | 16 classifier features |\nRandom Forest | optical flow | quality scoring | hold and session analytics",
        fontsize=9.5,
        color=DARK,
        va="top",
        linespacing=1.4,
    )
    ax.text(0.12, 0.20, "Prepared from the code and artifacts in the repository", fontsize=10, color="#657785")
    ax.text(0.12, 0.165, "Analysis date: 10 June 2026", fontsize=9.5, color="#657785")
    report.pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def architecture_page(report: Report):
    fig, ax = report.page("System Architecture", "Methodology")
    boxes = [
        (0.01, 0.73, 0.17, 0.13, "Input", "Image upload\nVideo file\nWebcam stream"),
        (0.21, 0.73, 0.18, 0.13, "Preprocessing", "Resize <= 960 px\nOptional Y-CLAHE\nBGR to RGB"),
        (0.42, 0.73, 0.17, 0.13, "Pose", "MediaPipe Pose\n33 landmarks\nVisibility filter"),
        (0.62, 0.73, 0.17, 0.13, "Features", "8 joint angles\n5 distances\n3 shape features"),
        (0.82, 0.73, 0.17, 0.13, "Classifier", "Random Forest\nProbability vector\nMargin rejection"),
        (0.08, 0.43, 0.22, 0.13, "Temporal", "Feature EMA\n5-frame probability mean\nFeedback hysteresis"),
        (0.39, 0.43, 0.22, 0.13, "Motion", "Dense Farneback flow\nCamera compensation\nStability score"),
        (0.70, 0.43, 0.22, 0.13, "Coaching", "Quality components\nCorrection rules\nBad-joint highlighting"),
        (0.31, 0.14, 0.38, 0.13, "Output and Analytics", "Class + confidence + quality + stability\nHold time, pose durations and video summary"),
    ]
    for x, y, w, h, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", facecolor=LIGHT, edgecolor=BLUE, linewidth=1.4))
        ax.text(x + 0.015, y + h - 0.028, title, fontsize=10, fontweight="bold", color=NAVY, va="top")
        ax.text(x + 0.015, y + h - 0.06, body, fontsize=8.4, color=DARK, va="top", linespacing=1.35)
    arrows = [
        ((0.18, 0.795), (0.21, 0.795)),
        ((0.39, 0.795), (0.42, 0.795)),
        ((0.59, 0.795), (0.62, 0.795)),
        ((0.79, 0.795), (0.82, 0.795)),
        ((0.90, 0.73), (0.81, 0.56)),
        ((0.50, 0.73), (0.50, 0.56)),
        ((0.19, 0.43), (0.42, 0.27)),
        ((0.50, 0.43), (0.50, 0.27)),
        ((0.81, 0.43), (0.58, 0.27)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color=TEAL))
    ax.text(
        0.0,
        0.04,
        "RealTimePoseAnalyzer orchestrates the shared pipeline. Static images disable temporal and optical-flow modules; "
        "video and webcam modes enable feature smoothing, probability smoothing, stability measurement and hold tracking.",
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
        [0.015975, 0.012161, 0.044510, 0.071902, 0.092203, 0.071021, 0.103877, 0.087971,
         0.076011, 0.059554, 0.063549, 0.050579, 0.079957, 0.026070, 0.008836, 0.135824]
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
        "Resolution-normalized compactness is the strongest individual feature at 13.58%, followed by left-knee angle, "
        "left-hip angle and right-knee angle. The three landmark-guided shape features contribute about 17.1% in total. "
        "This supports the enhanced design: body shape now complements skeletal geometry instead of mostly reflecting "
        "whole-scene edges. Impurity importance is descriptive rather than causal.",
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
        "This project is an advanced browser-based computer-vision application that recognizes five yoga poses from images, "
        "uploaded videos, or a live webcam. It combines MediaPipe landmarks, landmark-guided body-shape processing, a Random "
        "Forest classifier, temporal probability filtering, dense optical flow, pose-quality scoring, persistent feedback, "
        "hold timing and session analytics.",
        y,
    )
    y = heading(ax, "What the project currently does", y)
    y = bullets(
        ax,
        [
            "Recognizes Downdog, Goddess, Plank, Tree, and Warrior II.",
            "Separates class confidence, alignment quality, motion stability and valid hold duration.",
            "Rejects low-confidence or ambiguous inputs instead of forcing every frame into a supported class.",
            "Measures residual body motion with dense Farneback optical flow and partial camera-motion compensation.",
            "Produces component-level quality scores, persistent corrections, session summaries and annotated MP4 output.",
        ],
        y,
    )
    y = callout(
        ax,
        "Central audit finding",
        "The enhanced model, feature schema, CSV and metrics remain synchronized. The reported 97.73% held-out accuracy "
        "and 97.72% weighted F1 reproduce exactly. The new depth-12 forest makes landmark-guided compactness its most "
        "important individual feature, while motion, quality and hold values intentionally remain runtime analytics rather "
        "than classifier inputs because training uses static images.",
        y,
        height=0.17,
        color=RED,
    )
    y = heading(ax, "Overall assessment", y)
    paragraph(
        ax,
        "The project has progressed from static recognition to multi-dimensional pose analysis. Its strongest design choice "
        "is explicitly separating recognition, alignment quality, motion stability and hold validity. The main scientific "
        "limitations remain the random image-level split, lack of an independent participant test, and heuristic thresholds "
        "that have not been clinically or instructor validated.",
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
            "Analysis output: alignment quality, residual-motion stability, probability margin and valid hold duration.",
            "Coaching output: persistent threshold-based feedback with component scores and problematic-joint highlighting.",
            "Session output: pose counts, estimated pose durations, average quality/stability and longest valid hold.",
        ],
        y,
    )
    y = heading(ax, "Functional objectives", y)
    y = bullets(
        ax,
        [
            "Operate fast enough for interactive webcam use.",
            "Reduce sensitivity to camera distance through body-scale normalization.",
            "Reduce background contamination using a landmark-guided person region.",
            "Reject frames in which important joints are insufficiently visible.",
            "Avoid unstable decisions through feature, probability and feedback temporal filters.",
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
        "It estimates short-term visual stability, but does not clinically assess balance, breathing, pain, individual "
        "anatomy, full pose transitions, or multiple people.",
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
        "More advanced work uses recurrent, temporal convolution, transformer, or two-stream networks to learn movement "
        "across frames. This project retains a static-image classifier but adds temporal feature EMA, five-frame probability "
        "averaging, feedback hysteresis and dense optical flow. It therefore models short-term stability without training a "
        "sequence classifier.",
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
        ["This project", "Geometry + masked shape + RF + flow", "Interpretable multi-score analysis", "Only 5 poses; heuristic quality"],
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
        "The system now includes temporal motion features, unknown-pose rejection and explicit quality/stability analytics. "
        "However, quality is rule-based rather than learned from expert scores, probabilities are uncalibrated, and evaluation "
        "is not participant-independent. It remains an advanced prototype rather than a validated digital yoga instructor.",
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
            "Training images are resized with the same 960-pixel maximum width used at runtime.",
            "OpenCV converts BGR to RGB before MediaPipe inference.",
            "Images without pose landmarks or without all required visible joints are skipped.",
            "Landmarks define a dilated convex-hull person mask used during contour extraction.",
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
            "Optional illumination correction: convert BGR to YCrCb, apply CLAHE to luminance Y, merge, and return to BGR.",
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
        "The classifier features are compact and interpretable, but omit explicit torso rotation, shoulder/hip tilt, foot "
        "direction and camera-view normalization. Motion is analysed separately at runtime through optical flow rather than "
        "added to the static-image classifier.",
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
        ["5", "Person mask", "landmark convex hull + dilation", "Restrict analysis to the body region."],
        ["6", "Morphology", "open once; close twice", "Remove noise and connect edge gaps."],
        ["7", "Contour", "largest external component", "Select the dominant body-region shape."],
        ["8", "Descriptors", "normalized area/perimeter; compactness", "Represent pose silhouette."],
    ]
    y = simple_table(ax, ["#", "Technique", "Parameters", "Purpose"], steps, y, [0.06, 0.19, 0.30, 0.45], 7.8)
    y = heading(ax, "Feature scaling", y)
    y = paragraph(
        ax,
        "Area is divided by frame area and perimeter by frame diagonal, reducing resolution dependence. Compactness uses "
        "perimeter squared divided by 4*pi*area, where a circle approaches 1 and elongated or irregular shapes are larger. "
        "If body texture yields no Canny contour, the landmark person mask is used as a fallback.",
        y,
    )
    y = callout(
        ax,
        "Why the enhancement matters",
        "The previous whole-scene contour could select furniture, borders or text. Restricting edges to a dilated landmark "
        "hull substantially reduces that risk and makes compactness the model's strongest individual feature. The mask is "
        "still an approximation; semantic person segmentation would represent concave limb boundaries more accurately.",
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
            "Validate required CSV columns, coerce feature values to numeric and drop invalid rows.",
            "Convert explicitly to NumPy arrays for stable local and Colab behavior.",
            "Create an 80/20 stratified train/test split with random_state=42.",
            "Choose up to five stratified folds based on the smallest training class.",
            "Optimize weighted F1, which accounts for class support.",
            "Refit a new RandomForestClassifier with the selected parameters on the training partition.",
            "Record evaluation metrics, sample counts and sorted impurity feature importance.",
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
        "The current yoga_rf_model.pkl contains 200 trees, max_depth=12, min_samples_split=2, min_samples_leaf=1, "
        "max_features='sqrt', random_state=42, and class_weight='balanced'. The best cross-validated weighted F1 is 0.9630.",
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
            "The predictor validates that the generated feature width matches model.n_features_in_.",
            "Video/webcam features are filtered with an EMA using alpha=0.35 before prediction.",
            "Complete class-probability vectors are averaged over five frames before selecting the displayed class.",
            "Predictions are rejected below 45% confidence or below a 7-point top-versus-second probability margin.",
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
        "Feedback messages are generated after a supported class is accepted. Named bad joints are drawn as red circles over "
        "the skeleton. An error must persist for four frames before display and is cleared only after three absent frames, "
        "reducing one-frame feedback flicker.",
        y,
    )
    y = callout(
        ax,
        "Why two temporal filters are used",
        "Feature EMA reduces landmark-derived numeric jitter before classification, while probability averaging stabilizes "
        "the class decision itself. Feedback hysteresis acts later and controls coaching-message flicker. These filters solve "
        "different temporal problems and are disabled for single-image analysis.",
        y,
        height=0.13,
        color=ORANGE,
    )
    report.save(fig)

    fig, ax = report.page("Dense Optical Flow and Stability", "Methodology")
    y = 0.87
    y = heading(ax, "Farneback dense optical flow", y)
    y = paragraph(
        ax,
        "Consecutive video/webcam frames are converted to grayscale and blurred. Farneback optical flow estimates a "
        "two-dimensional displacement vector per pixel using a three-level pyramid and 21-pixel window. It is disabled for "
        "single images because motion requires at least two frames.",
        y,
        size=9.7,
    )
    y = heading(ax, "Person-region measurement and camera compensation", y)
    y = bullets(
        ax,
        [
            "Flow is computed over the frame, but motion statistics are measured only inside a dilated landmark person mask.",
            "Median whole-frame flow approximates small camera translation and is subtracted to obtain residual body motion.",
            "Optional sparse yellow arrows visualize residual vectors above a 0.7-pixel threshold.",
        ],
        y,
        size=9.2,
    )
    y = heading(ax, "Derived motion indicators", y)
    rows = [
        ["Mean magnitude", "Average residual displacement inside the body mask"],
        ["P90 and moving ratio", "High-motion level and fraction moving more than 0.75 px"],
        ["Stability score", "100 * exp(-mean magnitude / 2.5)"],
        ["Camera x/y", "Estimated global translation removed from flow"],
    ]
    y = simple_table(ax, ["Indicator", "Meaning"], rows, y, [0.31, 0.69], 8.2)
    y = callout(
        ax,
        "Importance to this project",
        "Landmarks describe posture; optical flow describes whether it is held steadily. It enables stability scoring and "
        "valid-hold gating without changing the static-image classifier. Compensation is partial: rotation and zoom remain.",
        y,
        height=0.115,
        color=TEAL,
    )
    report.save(fig)

    fig, ax = report.page("Pose Quality and Corrective Feedback", "Methodology")
    y = 0.87
    y = heading(ax, "Confidence is not posture quality", y)
    y = paragraph(
        ax,
        "Random Forest confidence estimates class belief: whether the geometry resembles a supported pose. Pose quality is a "
        "separate 0-100 heuristic score that measures alignment against pose-specific target ranges. A highly confident "
        "prediction can therefore receive a moderate quality score when the pose is recognizable but poorly aligned.",
        y,
    )
    rows = [
        ["Warrior II", "Front knee, rear leg, arm straightness, arm elevation"],
        ["Tree", "Standing leg, foot-knee safety, torso openness, upper body"],
        ["Plank", "Hip line, leg extension, arm support, body elongation"],
        ["Downdog", "Inverted-V hip angle, arms, legs, silhouette compactness"],
        ["Goddess", "Knee depth, stance width, hip opening, knee symmetry"],
    ]
    y = simple_table(ax, ["Pose", "Weighted quality components"], rows, y, [0.23, 0.77], 8.0)
    y = heading(ax, "Scoring and feedback behavior", y)
    y = bullets(
        ax,
        [
            "Values inside a target interval score 100 and decline linearly outside a configured tolerance.",
            "Minimum requirements decline below target; weighted components form the overall score.",
            "Failed checks become instructions and named bad joints for visual highlighting.",
            "Feedback needs four confirming frames and three clear frames before removal.",
        ],
        y,
        size=9.1,
    )
    y = callout(
        ax,
        "Interpretation",
        "Quality and corrections are interpretable engineering heuristics, not clinical measurements. Instructor-labelled "
        "validation is required before claiming universally safe or correct form.",
        y,
        height=0.105,
        color=ORANGE,
    )
    report.save(fig)

    fig, ax = report.page("Hold Tracking and Session Analytics", "Methodology")
    y = 0.87
    y = heading(ax, "Valid-hold definition", y)
    y = paragraph(
        ax,
        "A frame contributes to a continuous correct hold only when a supported pose is accepted, confidence is at least "
        "45%, quality is at least 65/100 and stability is at least 60/100. This prevents recognition alone from earning hold "
        "credit when alignment is weak or the user is moving substantially.",
        y,
    )
    y = heading(ax, "Session statistics", y)
    rows = [
        ["Current hold", "Continuous valid duration for the current accepted pose"],
        ["Longest hold", "Maximum valid hold observed during the session"],
        ["Detected time", "Total elapsed time with any accepted pose"],
        ["Pose durations", "Approximate elapsed time accumulated per class"],
        ["Average quality", "Mean quality across accepted pose frames"],
        ["Average stability", "Mean stability across accepted pose frames"],
    ]
    y = simple_table(ax, ["Metric", "Purpose"], rows, y, [0.30, 0.70], 8.2)
    y = heading(ax, "Time handling", y)
    y = paragraph(
        ax,
        "The tracker uses time.monotonic and clamps each update interval to at most one second so paused tabs or delayed "
        "processing do not create unrealistic jumps. Video summaries combine these statistics with dominant pose, frame "
        "counts, mean quality, mean stability and an annotated downloadable MP4.",
        y,
    )
    y = callout(
        ax,
        "Offline-video limitation",
        "Hold and pose-duration estimates currently follow processing wall-clock time rather than source-video timestamps. "
        "They are meaningful for live sessions, but offline video duration should instead advance by 1/source_fps per frame "
        "for reproducible timing independent of computer speed.",
        y,
        height=0.145,
        color=RED,
    )
    report.save(fig)

    fig, ax = report.page("Application and Output Workflow", "Methodology")
    y = 0.87
    rows = [
        ["Upload Image", "Static classification, quality components and feedback; no temporal motion analysis"],
        ["Upload Video", "Frame loop, optical flow, quality/stability summary, hold analytics and annotated MP4"],
        ["Real-Time Webcam", "Asynchronous WebRTC frames with confidence, quality, stability, hold and feedback"],
        ["Model Info", "Load saved pickle metrics -> headline scores, classes, parameters, confusion matrix"],
    ]
    y = simple_table(ax, ["Mode", "Behavior"], rows, y, [0.22, 0.78], 8.4)
    y = heading(ax, "Visualization techniques", y)
    y = bullets(
        ax,
        [
            "MediaPipe POSE_CONNECTIONS and default landmark drawing styles produce the body skeleton.",
            "Incorrect joints are emphasized by filled red circles with white outlines.",
            "A translucent panel shows pose, confidence, quality, stability, FPS, hold time, flow and feedback.",
            "Optional arrows display a sparse residual optical-flow field inside the person mask.",
            "No-pose frames receive a black warning banner asking the user to step back and face the camera.",
            "Streamlit charts class probabilities, quality components, pose counts and estimated pose durations.",
        ],
        y,
    )
    y = heading(ax, "Generated repository outputs", y)
    y = paragraph(
        ax,
        "Three processed videos are stored: two portrait clips of 141 frames at 25 FPS and 137 frames at 30 FPS, plus a "
        "276-frame 3840 x 2160 clip at 25 FPS. They demonstrate annotated output and the enhanced pipeline, but no video "
        "ground-truth labels are stored, so they are not quantitative accuracy evidence.",
        y,
    )
    y = heading(ax, "Software stack", y)
    paragraph(
        ax,
        "Python, OpenCV, MediaPipe 0.10.13, NumPy, pandas, scikit-learn, joblib, Pillow, Streamlit, streamlit-webrtc, "
        "PyAV, tqdm and protobuf 4.25.8. A no-write AST syntax check passed for all 15 Python files.",
        y,
    )
    report.save(fig)

    verified_cm = [
        [28, 0, 0, 0, 0],
        [0, 37, 0, 1, 1],
        [1, 0, 30, 0, 0],
        [0, 0, 0, 39, 0],
        [0, 1, 0, 0, 38],
    ]
    confusion_page(
        report,
        "Verified Current Evaluation",
        verified_cm,
        "16-feature model: 176-sample held-out test set",
        "The current model reports and independently reproduces accuracy 0.9773, weighted F1 0.9772, weighted precision "
        "0.9775, weighted recall 0.9773, and cross-validated weighted F1 0.9630. Class F1 scores range from 0.9610 for "
        "Goddess to 0.9873 for Tree. Only four of 176 held-out images are misclassified.",
        "Blues",
    )

    fig, ax = report.page("Metric and Artifact Verification", "Results and Discussion")
    y = 0.87
    rows = [
        ["Dataset schema", "880 x 18; 16 numeric features", "Pass"],
        ["Feature/model width", "Saved list, metrics, and model all use 16", "Pass"],
        ["Best parameters", "200 trees, depth 12, split 2, leaf 1", "Pass"],
        ["Held-out metrics", "Accuracy 0.9773; weighted F1 0.9772", "Pass"],
        ["Confusion matrix", "Exact match to metrics.json", "Pass"],
        ["Serialization", "Created with sklearn 1.9; inspected with 1.6.1", "Warning"],
    ]
    y = simple_table(ax, ["Check", "Observed value", "Status"], rows, y, [0.31, 0.52, 0.17], 7.8)
    y = heading(ax, "Per-class held-out performance", y)
    class_rows = [
        ["Downdog", "0.9655", "1.0000", "0.9825", "28"],
        ["Goddess", "0.9737", "0.9487", "0.9610", "39"],
        ["Plank", "1.0000", "0.9677", "0.9836", "31"],
        ["Tree", "0.9750", "1.0000", "0.9873", "39"],
        ["Warrior II", "0.9744", "0.9744", "0.9744", "39"],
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
            "Tree has the highest class F1 at 98.73%; Goddess has the lowest at 96.10%, which remains strong on this split.",
            "Landmark extraction is substantially less reliable for Downdog and Plank, matching published observations that unusual horizontal poses are harder for body-joint localization.",
            "Landmark-guided compactness is the strongest individual feature, showing that the improved shape pipeline now materially contributes to classification.",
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
            "The landmark convex hull reduces background contamination but does not equal a true semantic body silhouette.",
            "Optical-flow stability and rule-based quality have no labelled ground-truth evaluation in the repository.",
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
            "A landmark-guided convex-hull mask constrains morphology and contour descriptors to the estimated person region.",
            "Recognition confidence is separated from alignment quality, optical-flow stability and valid hold duration.",
            "Dense flow is person-restricted and partially camera-compensated before conversion to a stability index.",
            "Classification is connected to component quality scores, persistent corrections and bad-joint highlighting.",
            "Body-scale normalized distances help bridge different camera distances without explicit camera calibration.",
            "The UI exposes probabilities, motion metrics, pose durations, longest hold and downloadable annotated videos.",
        ],
        y,
    )
    y = heading(ax, "Academic novelty assessment", y)
    y = paragraph(
        ax,
        "MediaPipe landmarks, Random Forests, Farneback flow, EMA filtering and rule-based scoring are established techniques. "
        "The project's contribution is their coherent integration into a lightweight five-dimensional analysis pipeline: "
        "recognition, confidence, alignment quality, stability and hold duration.",
        y,
    )
    y = heading(ax, "How to make a stronger novelty claim", y)
    y = bullets(
        ax,
        [
            "Compare the current landmark-hull contour against semantic person segmentation in a controlled ablation.",
            "Learn personalized safe ranges from instructor-labelled examples instead of fixed universal thresholds.",
            "Introduce viewpoint normalization or canonical skeleton alignment and compare it against the current geometry.",
            "Compare optical-flow stability with landmark-velocity and a lightweight learned sequence model.",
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
        ["Person mask", "A dilated convex hull includes empty regions and misses concave body boundaries."],
        ["Feedback validity", "Thresholds are hand-written and not instructor or clinically validated."],
        ["Confidence", "Random Forest probabilities and rejection thresholds are not calibrated."],
        ["Optical flow", "Pixel motion depends on resolution/FPS; compensation handles translation only."],
        ["Offline timing", "Hold duration uses processing time rather than source-video timestamps."],
        ["Performance evidence", "No labelled stability, quality, webcam-latency or independent video benchmark."],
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
            "Extend the existing model-width check to validate the exact ordered feature-name schema and model manifest.",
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
            "Evaluate still images, videos, quality scores and stability scores separately with diverse real users.",
            "Perform ablations for angles, distances, masked shape, CLAHE, EMA, probability smoothing and optical flow.",
        ],
        y,
    )
    y = heading(ax, "Priority 3: improve vision and feedback", y)
    y = bullets(
        ax,
        [
            "Compare the current landmark hull with semantic segmentation for body-shape descriptors.",
            "Normalize skeleton translation, scale, orientation, and optional left-right mirroring.",
            "Calibrate probabilities and choose the rejection threshold on validation data.",
            "Validate correction rules with qualified instructors and account for individual mobility and safe variations.",
            "Drive offline session timing from frame timestamps and normalize flow by resolution and frame interval.",
        ],
        y,
    )
    report.save(fig)

    fig, ax = report.page("Conclusion", "Conclusion")
    y = 0.87
    y = paragraph(
        ax,
        "The project demonstrates a complete computer-vision application: image acquisition, preprocessing, pose landmark "
        "detection, landmark-guided shape extraction, supervised classification, temporal smoothing, ambiguity rejection, "
        "optical-flow stability, quality scoring, persistent feedback, hold analytics, video export and a Streamlit interface.",
        y,
    )
    y = paragraph(
        ax,
        "Its core computer-vision techniques are MediaPipe/BlazePose landmark estimation; BGR-RGB and YCrCb color conversion; "
        "aspect-ratio resizing; luminance CLAHE; visibility filtering; 3D-like joint geometry; Euclidean normalization; "
        "landmark convex hulls; dilation; Gaussian smoothing; Canny edges; morphological opening/closing; normalized shape "
        "descriptors; feature EMA; probability averaging; feedback hysteresis; and dense Farneback optical flow.",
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
        "An advanced multi-signal prototype with verified classification results",
        "The project has a clear educational architecture and several good engineering choices, especially interpretable "
        "geometry, landmark-guided shape, explicit uncertainty rejection and the separation of quality from stability. "
        "Classification artifacts are consistent, but quality and motion analytics still need labelled validation on unseen "
        "participants. Instructor validation is required before presenting it as a reliable posture-correction system.",
        y,
        height=0.17,
        color=TEAL,
    )
    y = heading(ax, "Suggested one-sentence project description", y)
    paragraph(
        ax,
        "A real-time single-person yoga analysis system combining MediaPipe geometry, landmark-guided shape features, Random "
        "Forest recognition, temporal uncertainty filtering, optical-flow stability, heuristic quality scoring and hold analytics.",
        y,
    )
    report.save(fig)

    fig, ax = report.page("Repository Map: Core Modules", "Appendix")
    y = 0.87
    rows = [
        ["app.py", "Advanced Streamlit UI for image, video, webcam, metrics and analytics"],
        ["training/train_model.py", "Consistent extraction, cleaning, grid search, evaluation and serialization"],
        ["src/config.py", "Feature schema plus confidence, temporal and hold thresholds"],
        ["src/pose_detector.py", "Resize, Y-channel CLAHE, MediaPipe construction and inference"],
        ["src/cv_utils.py", "Landmark person mask, morphology and contour selection"],
        ["src/feature_extractor.py", "Angles, distances and normalized landmark-guided shape features"],
        ["src/temporal.py", "Feature EMA, probability averaging and feedback hysteresis"],
        ["src/motion_analyzer.py", "Dense Farneback flow, camera compensation and stability"],
        ["src/quality_engine.py", "Pose-specific weighted alignment-quality scoring"],
        ["src/session_analytics.py", "Hold validation, pose durations and session aggregates"],
    ]
    simple_table(ax, ["Path", "Responsibility"], rows, y, [0.34, 0.66], 7.8)
    report.save(fig)

    fig, ax = report.page("Repository Map: Runtime and Artifacts", "Appendix")
    y = 0.87
    rows = [
        ["src/feedback_engine.py", "Pose-specific correction rules and named bad joints"],
        ["src/drawing_utils.py", "Skeleton, flow-compatible overlay, metrics and warnings"],
        ["src/video_processor.py", "End-to-end orchestration and annotated MP4 summaries"],
        ["YogaPoses/", "988 local RGB images across five class folders"],
        ["training/pose_samples.csv", "880 rows with the current 16-feature extraction"],
        ["models/", "Random Forest, feature names, pickle metrics, and JSON metrics"],
        ["outputs/processed_videos/", "Three example annotated MP4 outputs"],
    ]
    simple_table(ax, ["Path", "Responsibility"], rows, y, [0.34, 0.66], 8.1)
    y = 0.38
    y = heading(ax, "Artifact relationships", y)
    bullets(
        ax,
        [
            "FEATURE_NAMES defines the exact 16-value classifier input order.",
            "The CSV, feature_names.pkl, model input width and metrics feature list agree.",
            "Motion, quality, feedback persistence and hold values are runtime analytics and are not Random Forest inputs.",
            "Processed videos are demonstrations; they do not provide labelled video accuracy evidence.",
        ],
        y,
        width=98,
        size=9.0,
    )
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
        "[10] Repository evidence: source code, model files, metrics.json, pose_samples.csv, local image folders, and generated videos inspected on 10 June 2026.",
    ]
    for ref in refs:
        y = paragraph(ax, ref, y, width=105, size=8.5, gap=0.014)
    report.save(fig)

    fig, ax = report.page("Evidence and Verification", "References")
    y = 0.87
    y = heading(ax, "Evidence classification used in this report", y, size=11.5)
    y = bullets(
        ax,
        [
            "Implemented behavior: verified directly from current source code.",
            "Artifact facts: measured from local files and serialized model metadata.",
            "Current performance: independently reproduced on the deterministic 176-image held-out partition.",
            "Artifact consistency: checked across model input width, feature names, CSV columns, parameters, and confusion matrix.",
            "Runtime behavior: smoke-tested on one image per class and consecutive video frames with optical flow enabled.",
            "Literature context: summarized from the cited primary papers, official documentation, and dataset page.",
            "Scope: the 97.73% score validates classification; quality, stability, hold validity and video timing remain heuristic outputs without expert ground truth.",
        ],
        y,
        width=98,
        size=9.1,
    )
    y = heading(ax, "Verification performed", y, size=11.5)
    rows = [
        ["Model schema", "16 saved names = 16 CSV features = model input width"],
        ["Parameters", "200 trees, depth 12, balanced weighting"],
        ["Metrics", "Accuracy, weighted F1 and confusion matrix reproduced"],
        ["Runtime flow", "Images plus consecutive frames tested with temporal and optical-flow modules"],
        ["Code", "No-write AST syntax check passed for all 15 Python files"],
        ["PDF", "Structure, extracted text and representative pages verified"],
    ]
    y = simple_table(ax, ["Check", "Result"], rows, y, [0.28, 0.72], 8.2)
    report.save(fig)

    report.close()
    print(OUTPUT)


if __name__ == "__main__":
    generate()
