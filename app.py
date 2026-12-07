from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


class EmotionCNN(nn.Module):
    def __init__(self, version: int, num_classes: int) -> None:
        super().__init__()
        if version == 1:
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((3, 3)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 3 * 3, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes),
            )
        else:
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 96, 3, padding=1),
                nn.BatchNorm2d(96),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(96, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 2 * 2, 128),
                nn.ReLU(),
                nn.Dropout(0.40 if version == 3 else 0.25),
                nn.Linear(128, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_emotion_model(model_path: Path) -> tuple[EmotionCNN, list[str], torch.device]:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved model not found: {model_path}. "
            "Place emotion_final.pth beside app.py."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    class_names = checkpoint["class_names"]
    model = EmotionCNN(
        version=checkpoint["model_version"],
        num_classes=len(class_names),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, device


def predict_emotion(
    frame: np.ndarray,
    model: EmotionCNN,
    face_detector: cv2.CascadeClassifier,
    class_names: list[str],
    device: torch.device,
) -> tuple[str, tuple[int, int, int, int] | None]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    if len(faces) == 0:
        return "No face detected", None

    x, y, width, height = map(
        int, max(faces, key=lambda box: box[2] * box[3])
    )
    face = cv2.resize(gray[y : y + height, x : x + width], (48, 48))
    image = np.asarray(face, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        predicted_id = int(probabilities.argmax().item())

    confidence = float(probabilities[predicted_id].item()) * 100
    return f"{class_names[predicted_id]} ({confidence:.2f}%)", (
        x,
        y,
        width,
        height,
    )


def main() -> None:
    model_path = Path(__file__).with_name("emotion_final.pth")
    model, class_names, device = load_emotion_model(model_path)

    detector_path = (
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    face_detector = cv2.CascadeClassifier(detector_path)
    if face_detector.empty():
        raise RuntimeError(f"Could not load face detector: {detector_path}")

    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError(
                "Could not access webcam. Check camera permissions "
                "and close other apps using it."
            )

        print("Webcam running. Press Q in the video window to quit.")
        while True:
            ret, frame = camera.read()
            if not ret:
                raise RuntimeError(
                    "Could not read a webcam frame. Check that the camera "
                    "is not being used by another app."
                )

            prediction, face_box = predict_emotion(
                frame, model, face_detector, class_names, device
            )
            if face_box is not None:
                x, y, width, height = face_box
                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), (0, 255, 0), 2
                )

            cv2.putText(
                frame,
                prediction,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.imshow("EmotionSense AI - Live Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
