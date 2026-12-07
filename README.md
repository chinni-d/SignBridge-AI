# SignBridge AI

This project has two separate webcam apps:

- **Sign-language recognition** — Stream live video or upload a clip to recognize
  signs with the pretrained WLASL model.
- **Emotion recognition** — Show a live webcam window with emotion predictions.

Neither app trains a model. The sign app needs an internet browser for its live
camera view; the emotion app opens its own desktop window.

## 1. Set up

You need Python 3.12, Git, and a webcam. Clone the project and its sign-model
repository:

```powershell
git clone --recurse-submodules <repository-url>
cd <project-folder>
```

If you already have the project files, skip the clone commands. If the sign
model folder is empty, run:

```powershell
git submodule update --init --recursive
```

Create a Python environment and install the app dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 2. Run sign-language recognition

From the project folder, run:

```powershell
python -m streamlit run sign_app.py
```

Open the local address printed in the terminal (usually `http://localhost:8501`).

- Select **Live** and allow camera access in your browser to see live
  predictions.
- Select **Upload** to choose a video clip and run a prediction.

The pretrained sign model is in the
`WLASL-Sign-Language-Recognition` submodule. You do not need to retrain it.

## 3. Run emotion recognition

Close the sign app first so it releases the webcam. Then run:

```powershell
python app.py
```

The emotion app opens a webcam window. Press **Q** in that window to quit.
It needs `emotion_final.pth` in the same folder as `app.py`.

## Troubleshooting

- **Camera does not start:** Allow camera access in the browser or operating
  system, and close other apps that may be using the webcam.
- **Sign model folder is missing:** Run
  `git submodule update --init --recursive` from the project folder.
- **Python command is not found:** Install Python 3.12 and make sure the
  Windows Python launcher (`py`) is available.

`SignBridgeAI1.ipynb` is a separate notebook and may need extra packages for
its training or data-preparation cells. The two apps above do not require
retraining.
