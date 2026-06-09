from __future__ import annotations

import tempfile
from pathlib import Path

import av
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.config import DEFAULT_MODEL_PATH, METRICS_PATH, OUTPUT_DIR
from src.predictor import YogaPosePredictor
from src.video_processor import RealTimePoseAnalyzer, process_video_file

st.set_page_config(
    page_title="Advanced Yoga Pose Analyzer",
    page_icon="🧘",
    layout="wide",
)


@st.cache_resource
def load_predictor(model_path: str):
    return YogaPosePredictor(model_path)


def bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def show_prediction_panel(info: dict, show_stability: bool = True):
    pose = info.get("display_pose") or info.get("pose") or "Not detected"
    confidence = float(info.get("confidence", 0.0))
    quality = float(info.get("quality_score", 0.0))
    stability = float(info.get("stability_score", 0.0))
    hold = float(info.get("hold_seconds", 0.0))
    feedback = info.get("feedback", [])
    probabilities = info.get("probabilities", {})

    columns = st.columns(4 if show_stability else 3)
    columns[0].metric("Predicted pose", pose)
    columns[1].metric("Class confidence", f"{confidence:.1f}%")
    columns[2].metric("Pose quality", f"{quality:.0f}/100")
    if show_stability:
        columns[3].metric("Stability", f"{stability:.0f}/100")

    if hold > 0:
        st.metric("Continuous correct hold", f"{hold:.1f} s")

    st.subheader("Feedback")
    for message in feedback:
        st.write(f"- {message}")

    components = info.get("quality_components", {})
    if components:
        st.subheader("Joint/alignment component scores")
        component_df = pd.DataFrame(
            sorted(components.items(), key=lambda item: item[1]),
            columns=["Component", "Score"],
        ).set_index("Component")
        st.bar_chart(component_df)
        if info.get("quality_explanation"):
            st.caption(info["quality_explanation"])

    if show_stability and info.get("motion"):
        motion = info["motion"]
        st.subheader("Optical-flow motion analysis")
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean residual flow", f"{motion.get('mean_magnitude', 0.0):.3f} px")
        c2.metric("90th percentile flow", f"{motion.get('p90_magnitude', 0.0):.3f} px")
        c3.metric("Moving body pixels", f"{motion.get('moving_pixel_ratio', 0.0) * 100:.1f}%")

    if probabilities:
        st.subheader("Prediction probabilities")
        prob_df = pd.DataFrame(
            sorted(probabilities.items(), key=lambda item: item[1], reverse=True),
            columns=["Pose", "Confidence (%)"],
        )
        st.bar_chart(prob_df.set_index("Pose"))


class YogaWebcamProcessor(VideoProcessorBase):
    def __init__(
        self,
        predictor,
        enhance_lighting: bool,
        enable_optical_flow: bool,
        show_optical_flow: bool,
        enable_feature_smoothing: bool,
        enable_feedback_persistence: bool,
    ):
        self.analyzer = RealTimePoseAnalyzer(
            predictor,
            static_image_mode=False,
            enhance_lighting=enhance_lighting,
            enable_optical_flow=enable_optical_flow,
            show_optical_flow=show_optical_flow,
            enable_feature_smoothing=enable_feature_smoothing,
            enable_feedback_persistence=enable_feedback_persistence,
        )

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        annotated, _ = self.analyzer.process_frame(image)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.title("🧘 Advanced Yoga Pose Recognition, Motion Analysis and Correction")
st.write(
    "The application combines MediaPipe pose landmarks, 3D geometry, classical image processing, "
    "Random Forest classification, optical flow, stability analysis and rule-based corrective feedback."
)

with st.sidebar:
    st.header("Settings")
    model_path = st.text_input("Model path", value=str(DEFAULT_MODEL_PATH))
    enhance_lighting = st.checkbox("Improve lighting with CLAHE", value=False)
    enable_feature_smoothing = st.checkbox("Smooth geometric features over time", value=True)
    enable_feedback_persistence = st.checkbox("Require persistent errors before feedback", value=True)
    enable_optical_flow = st.checkbox("Enable optical-flow stability analysis", value=True)
    show_optical_flow = st.checkbox(
        "Draw optical-flow arrows",
        value=False,
        disabled=not enable_optical_flow,
    )
    mode = st.radio(
        "Select mode",
        ["Upload Image", "Upload Video", "Real-Time Webcam", "Model Info"],
    )

model_file = Path(model_path)
if not model_file.exists():
    st.error(
        "Model file not found. Train/retrain the model first:\n\n"
        'python training/train_model.py --dataset "path/to/YogaPoses"'
    )
    st.stop()

predictor = load_predictor(str(model_file))

if mode == "Upload Image":
    st.info("Optical flow requires consecutive frames, so image mode reports classification and pose quality only.")
    uploaded_image = st.file_uploader(
        "Upload a yoga image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        frame_bgr = pil_to_bgr(image)

        analyzer = RealTimePoseAnalyzer(
            predictor,
            static_image_mode=True,
            enhance_lighting=enhance_lighting,
            smooth_window=1,
            enable_optical_flow=False,
            enable_feature_smoothing=False,
            enable_feedback_persistence=False,
        )
        annotated, info = analyzer.process_frame(frame_bgr)
        analyzer.close()

        left, right = st.columns([2, 1])
        with left:
            st.image(bgr_to_rgb(annotated), caption="Processed image", use_container_width=True)
        with right:
            show_prediction_panel(info, show_stability=False)

elif mode == "Upload Video":
    uploaded_video = st.file_uploader("Upload a yoga video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_video is not None:
        OUTPUT_DIR.joinpath("processed_videos").mkdir(parents=True, exist_ok=True)
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_input:
            temp_input.write(uploaded_video.read())
            input_path = temp_input.name

        output_path = str(
            OUTPUT_DIR / "processed_videos" / f"processed_{Path(uploaded_video.name).stem}.mp4"
        )

        if st.button("Process video", type="primary"):
            with st.spinner("Processing every frame. Optical flow increases processing time..."):
                summary = process_video_file(
                    input_path,
                    output_path,
                    predictor,
                    enhance_lighting=enhance_lighting,
                    enable_optical_flow=enable_optical_flow,
                    show_optical_flow=show_optical_flow,
                )

            st.success("Video processing completed.")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Dominant pose", summary["dominant_pose"] or "Not detected")
            c2.metric("Average quality", f"{summary['average_quality']:.1f}/100")
            c3.metric("Average stability", f"{summary['average_stability']:.1f}/100")
            c4.metric("Longest correct hold", f"{summary['longest_hold_seconds']:.1f} s")
            st.write(f"Processed frames: **{summary['processed_frames']}**")

            if summary["pose_counts"]:
                st.subheader("Pose detections by frame")
                st.bar_chart(pd.Series(summary["pose_counts"], name="Frames"))
            if summary.get("pose_durations"):
                st.subheader("Approximate time per detected pose")
                st.bar_chart(pd.Series(summary["pose_durations"], name="Seconds"))

            st.video(output_path)
            with open(output_path, "rb") as file:
                st.download_button(
                    "Download processed video",
                    data=file,
                    file_name=Path(output_path).name,
                    mime="video/mp4",
                )

elif mode == "Real-Time Webcam":
    st.info(
        "Click START and allow camera access. The overlay displays class confidence, pose quality, "
        "optical-flow stability, hold time, FPS and persistent correction feedback."
    )
    webrtc_streamer(
        key="yoga-webcam",
        video_processor_factory=lambda: YogaWebcamProcessor(
            predictor=predictor,
            enhance_lighting=enhance_lighting,
            enable_optical_flow=enable_optical_flow,
            show_optical_flow=show_optical_flow,
            enable_feature_smoothing=enable_feature_smoothing,
            enable_feedback_persistence=enable_feedback_persistence,
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

elif mode == "Model Info":
    st.subheader("Model information")
    st.write(f"Loaded model: `{model_file}`")
    st.warning(
        "The enhanced contour pipeline uses landmark-guided masking and resolution-normalized shape features. "
        "Retrain the model with the enhanced training script before using this application."
    )

    if METRICS_PATH.exists():
        metrics = joblib.load(METRICS_PATH)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        c2.metric("F1 weighted", f"{metrics.get('f1_weighted', 0):.4f}")
        c3.metric("Precision", f"{metrics.get('precision_weighted', 0):.4f}")
        c4.metric("Recall", f"{metrics.get('recall_weighted', 0):.4f}")

        st.write("Classes:", ", ".join(metrics.get("classes", [])))
        st.write("Best parameters:", metrics.get("best_params", {}))

        if "confusion_matrix" in metrics:
            st.subheader("Confusion matrix")
            labels = metrics.get("classes", [])
            cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
            st.dataframe(cm, use_container_width=True)
    else:
        st.warning("No metrics file found. Train the model to generate model metrics.")
