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
    page_title="Real-Time Yoga Pose Detector",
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


def show_prediction_panel(info: dict):
    pose = info.get("pose") or "Not detected"
    confidence = float(info.get("confidence", 0.0))
    feedback = info.get("feedback", [])
    probabilities = info.get("probabilities", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted pose", pose)
    c2.metric("Confidence", f"{confidence:.1f}%")
    c3.metric("FPS", f"{float(info.get('fps', 0.0)):.1f}")

    st.subheader("Feedback")
    for message in feedback:
        st.write(f"- {message}")

    if probabilities:
        st.subheader("Prediction probabilities")
        prob_df = pd.DataFrame(
            sorted(probabilities.items(), key=lambda item: item[1], reverse=True),
            columns=["Pose", "Confidence (%)"],
        )
        st.bar_chart(prob_df.set_index("Pose"))


class YogaWebcamProcessor(VideoProcessorBase):
    def __init__(self):
        self.predictor = load_predictor(str(DEFAULT_MODEL_PATH))
        self.analyzer = RealTimePoseAnalyzer(
            self.predictor,
            static_image_mode=False,
            enhance_lighting=st.session_state.get("enhance_lighting", False),
        )

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        annotated, _ = self.analyzer.process_frame(image)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.title("🧘 Real-Time Yoga Pose Recognition and Correction")
st.write(
    "Upload an image/video or use your webcam to classify yoga poses, display confidence, "
    "draw the skeleton, and show correction feedback."
)

with st.sidebar:
    st.header("Settings")
    model_path = st.text_input("Model path", value=str(DEFAULT_MODEL_PATH))
    st.session_state["enhance_lighting"] = st.checkbox("Improve lighting with histogram equalization", value=False)
    mode = st.radio("Select mode", ["Upload Image", "Upload Video", "Real-Time Webcam", "Model Info"])

model_file = Path(model_path)
if not model_file.exists():
    st.error(
        "Model file not found. Train the model first:\n\n"
        "python training/train_model.py --dataset \"path/to/YogaPoses\""
    )
    st.stop()

predictor = load_predictor(str(model_file))

if mode == "Upload Image":
    uploaded_image = st.file_uploader("Upload a yoga image", type=["jpg", "jpeg", "png", "bmp", "webp"])

    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        frame_bgr = pil_to_bgr(image)

        analyzer = RealTimePoseAnalyzer(
            predictor,
            static_image_mode=True,
            enhance_lighting=st.session_state["enhance_lighting"],
            smooth_window=1,
        )
        annotated, info = analyzer.process_frame(frame_bgr)
        analyzer.close()

        left, right = st.columns([2, 1])
        with left:
            st.image(bgr_to_rgb(annotated), caption="Processed image", use_container_width=True)
        with right:
            show_prediction_panel(info)

elif mode == "Upload Video":
    uploaded_video = st.file_uploader("Upload a yoga video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_video is not None:
        OUTPUT_DIR.joinpath("processed_videos").mkdir(parents=True, exist_ok=True)

        suffix = Path(uploaded_video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_input:
            temp_input.write(uploaded_video.read())
            input_path = temp_input.name

        output_path = str(OUTPUT_DIR / "processed_videos" / f"processed_{Path(uploaded_video.name).stem}.mp4")

        if st.button("Process video"):
            with st.spinner("Processing video. This may take a few minutes depending on video length..."):
                summary = process_video_file(
                    input_path,
                    output_path,
                    predictor,
                    enhance_lighting=st.session_state["enhance_lighting"],
                )

            st.success("Video processing completed.")
            st.write(f"Dominant pose: **{summary['dominant_pose'] or 'Not detected'}**")
            st.write(f"Processed frames: {summary['processed_frames']}")
            if summary["pose_counts"]:
                st.bar_chart(pd.Series(summary["pose_counts"], name="Frames"))

            st.video(output_path)
            with open(output_path, "rb") as file:
                st.download_button(
                    "Download processed video",
                    data=file,
                    file_name=Path(output_path).name,
                    mime="video/mp4",
                )

elif mode == "Real-Time Webcam":
    st.info("Click START and allow camera permission. The live screen shows pose name, confidence, FPS, and correction feedback.")
    webrtc_streamer(
        key="yoga-webcam",
        video_processor_factory=YogaWebcamProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

elif mode == "Model Info":
    st.subheader("Model information")
    st.write(f"Loaded model: `{model_file}`")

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
