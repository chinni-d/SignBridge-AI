from pathlib import Path
import sys
import tempfile
import threading
from collections import deque
from typing import Any

import av
import cv2
import numpy as np
import streamlit as st
import torch
from streamlit_webrtc import (
    RTCConfiguration,
    VideoProcessorBase,
    WebRtcMode,
    webrtc_streamer,
)


SIGN_MODEL_DIR = Path(__file__).resolve().parent / "WLASL-Sign-Language-Recognition"
if not SIGN_MODEL_DIR.is_dir():
    raise FileNotFoundError(f"Sign model folder not found: {SIGN_MODEL_DIR}")

sys.path.insert(0, str(SIGN_MODEL_DIR))
from i3d_predictor import I3DSignPredictor, VIDEO_EXTENSIONS  # type: ignore[reportMissingImports]
from i3d_modern.data import frames_to_tensor, resize_short_side  # type: ignore[reportMissingImports]
from i3d_modern.transforms import CenterCrop  # type: ignore[reportMissingImports]


@st.cache_resource
def load_predictor() -> I3DSignPredictor:
    return I3DSignPredictor()


class LiveSignPredictor:
    def __init__(self, predictor: I3DSignPredictor, top_k: int = 3) -> None:
        self.predictor = predictor
        self.top_k = top_k
        self.stride = max(1, predictor.clip_frames // 4)
        self.frames: deque[np.ndarray] = deque(maxlen=predictor.clip_frames)
        self.frames_since_prediction = 0
        self.predicting = False
        self.predictions: list[tuple[str, float]] = []
        self.status = f"Collecting {predictor.clip_frames} frames..."
        self.lock = threading.Lock()

    def _predict(self, frames: np.ndarray) -> None:
        try:
            frames = CenterCrop(self.predictor.image_size)(frames)
            inputs = frames_to_tensor(frames).unsqueeze(0).to(self.predictor.device)

            with torch.inference_mode():
                frame_logits = self.predictor.model(inputs)
                logits = frame_logits.max(dim=2).values
                probabilities = torch.softmax(logits, dim=1)[0]
                values, indices = probabilities.topk(
                    min(self.top_k, probabilities.numel())
                )

            predictions = [
                (
                    self.predictor.labels.get(int(index), str(int(index))),
                    float(probability),
                )
                for probability, index in zip(values.cpu(), indices.cpu())
            ]
            with self.lock:
                self.predictions = predictions
                self.status = "Live predictions"
        except (RuntimeError, ValueError, cv2.error) as exc:
            with self.lock:
                self.status = f"Prediction failed: {exc}"
        finally:
            with self.lock:
                self.predicting = False

    def process_frame(self, image: np.ndarray) -> list[str]:
        rgb_frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_frame = resize_short_side(rgb_frame, self.predictor.resize_size)

        frames_to_predict = None
        with self.lock:
            self.frames.append(rgb_frame)
            self.frames_since_prediction += 1
            if (
                len(self.frames) == self.predictor.clip_frames
                and self.frames_since_prediction >= self.stride
                and not self.predicting
            ):
                frames_to_predict = np.stack(tuple(self.frames), axis=0)
                self.frames_since_prediction = 0
                self.predicting = True
                self.status = "Updating predictions..."

        if frames_to_predict is not None:
            threading.Thread(
                target=self._predict,
                args=(frames_to_predict,),
                daemon=True,
            ).start()

        with self.lock:
            predictions = list(self.predictions)
            status = self.status

        return (
            [f"{gloss}: {probability:.1%}" for gloss, probability in predictions]
            if predictions
            else [status]
        )


class LiveCameraProcessor(VideoProcessorBase):
    def __init__(self, predictor: I3DSignPredictor) -> None:
        self.live_predictor = LiveSignPredictor(predictor)

    def recv(self, frame: Any) -> Any:
        image = frame.to_ndarray(format="bgr24")
        for index, line in enumerate(self.live_predictor.process_frame(image)):
            cv2.putText(
                image,
                line,
                (16, 32 + index * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
        return av.VideoFrame.from_ndarray(image, format="bgr24")


def render_predictions(result: dict[str, Any]) -> None:
    predictions = result["top_k"]
    if not predictions:
        st.warning("The model did not return any predictions.")
        return

    st.success(f"Predicted sign: {predictions[0]['gloss']}")
    st.table(
        [
            {
                "Rank": item["rank"],
                "Sign": item["gloss"],
                "Confidence": f"{item['probability']:.2%}",
            }
            for item in predictions
        ]
    )


def main() -> None:
    st.set_page_config(page_title="SignBridge AI")
    st.title("SignBridge AI")

    live_tab, upload_tab = st.tabs(["Live", "Upload"])
    predictor = load_predictor()

    with live_tab:
        rtc_configuration = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )
        webrtc_streamer(
            key="sign-live-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_configuration,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: LiveCameraProcessor(predictor),
            async_processing=True,
        )

    with upload_tab:
        uploaded_file = st.file_uploader(
            "Choose a sign-language video",
            type=[extension.lstrip(".") for extension in sorted(VIDEO_EXTENSIONS)],
        )
        if uploaded_file is not None:
            video_bytes = uploaded_file.getvalue()
            st.video(video_bytes)

            if st.button("Recognize sign", type="primary"):
                suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
                with tempfile.TemporaryDirectory() as temp_dir:
                    video_path = Path(temp_dir) / f"input{suffix}"
                    video_path.write_bytes(video_bytes)
                    with st.spinner("Running prediction..."):
                        result = predictor.predict_video(video_path, top_k=3)
                render_predictions(result)


if __name__ == "__main__":
    main()
