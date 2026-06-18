# Real-Time Yoga Pose Recognition and Correction

This project upgrades a simple yoga pose classifier into a computer-vision application.
It supports:

- Image upload pose detection
- Video upload pose detection
- Real-time webcam pose detection
- MediaPipe skeleton overlay
- Pose confidence score
- Joint-angle based correction feedback
- Model metrics dashboard

## 1. Create environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Dataset format

Use the Yoga Pose dataset with this folder structure:

```text
YogaPoses/
├── downdog/
├── goddess/
├── plank/
├── tree/
└── warrior2/
```

## 3. Train the model

```bash
python training/train_model.py --dataset "D:/path/to/YogaPoses"
```

This creates:

```text
models/yoga_rf_model.pkl
models/feature_names.pkl
models/metrics.pkl
models/metrics.json
training/pose_samples.csv
training/preprocessing_samples/<pose>/<image>/<step>.jpg
```

To export only the intermediate preprocessing images without retraining:

```bash
python training/train_model.py --dataset "YogaPoses" --preprocessing-only
```

Use `--samples-per-class 5` or `--preprocessing-output "outputs/preprocessing"`
to change the sample count or destination.

## 4. Run the UI

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## 5. Notes

- Real-time webcam mode shows **confidence**, not true accuracy. Accuracy is only measured on labelled test data.
- Keep your whole body visible in the webcam frame.
- Stand 2-3 meters away from the camera for better landmark detection.
- Use good lighting and a simple background for better results.
