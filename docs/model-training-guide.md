# OSAI Model Training & Google Colab Pipeline Guide

This guide provides instructions for training, evaluating, and exporting the vehicle horn acoustic classifier for **OSAI** using the Google Colab notebook [`notebooks/osai_model_training.ipynb`](../notebooks/osai_model_training.ipynb).

---

## 1. Architectural Strategy & Model Selection

### Why YAMNet Transfer Learning?
Rather than training a deep convolutional network from scratch on a small dataset (which leads to severe overfitting and poor acoustic generalization), OSAI leverages **YAMNet** via transfer learning:
* **Pretrained AudioSet Backbone:** YAMNet is a lightweight MobileNet-based deep neural network pretrained on Google AudioSet (over 2 million 10-second YouTube audio clips across 521 audio event classes).
* **Frozen Feature Extractor:** YAMNet processes 16 kHz raw audio waveforms and outputs dense, semantically rich **1,024-dimensional feature embeddings**.
* **Clip-Level Aggregation:** Slices of 1-second audio produce overlapping sliding frames. We apply **temporal mean-pooling** across frames to yield a robust, fixed-length 1,024-dimensional clip representation.
* **Regularized Classification Head:** A compact Multi-Layer Perceptron (MLP) with L2 weight regularization ($10^{-3}$), Batch Normalization, and Dropout (0.4 and 0.2) maps the embeddings to a single probability score:
  $$\hat{y} = \sigma(W_2 \cdot \text{ReLU}(W_1 \cdot e + b_1) + b_2) \in [0.0, 1.0]$$
* **Linear Baseline Comparison:** An $L_2$-regularized Logistic Regression model is trained in parallel on the same embeddings to benchmark against simple linear separability.

---

## 2. Google Drive & Dataset Setup for Google Colab

### A. Folder Structure in Google Drive
Before launching Google Colab, organize your Google Drive with the following folder structure:

```
My Drive/
└── OSAI/
    ├── datasets/
    │   └── HornBase/
    │       ├── Dataset.zip (or uncompressed Dataset/ folder)
    │       ├── hornbase.csv
    │       ├── hornbase_train.csv
    │       └── hornbase_test.csv
    └── models/           <-- (Notebook will automatically save outputs here)
```

> **IMPORTANT:**  
> In Google Colab, paths mounted via Google Drive appear at:  
> `/content/drive/MyDrive/OSAI/datasets/HornBase`  
> If you place the files elsewhere in your Drive, update the `DATASET_ROOT` path in **Cell 4** of the notebook.

### B. HornBase Dataset Attribution
* **Authors:** S. S. Sapatnekar and M. M. Sharma
* **Dataset Title:** *HornBase: An Audio Dataset for Car Horn Detection*
* **Repository:** Mendeley Data, V2, 2021 ([https://data.mendeley.com/datasets/y5stjsnp8s/2](https://data.mendeley.com/datasets/y5stjsnp8s/2))
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## 3. Step-by-Step Google Colab Execution

### Step 1: Open the Notebook in Google Colab
1. Go to [Google Colab](https://colab.research.google.com/).
2. Click **File** $\rightarrow$ **Upload notebook**.
3. Select `notebooks/osai_model_training.ipynb` from your local project repository.

### Step 2: Configure Colab Hardware Accelerator (Optional but Recommended)
* Click **Runtime** $\rightarrow$ **Change runtime type**.
* Under **Hardware accelerator**, select **T4 GPU** (or standard CPU—YAMNet feature extraction on 1,080 one-second clips takes under 2 minutes on CPU and ~30 seconds on GPU).

### Step 3: Run the Cells Sequentially
Execute the notebook cells top to bottom:
1. **Section 1–2 (Environment & Dependencies):** Installs `tensorflow-hub`, `librosa`, and `soundfile`, and fixes random seeds (`SEED = 42`).
2. **Section 3 (Mount Google Drive):** Click the link / grant permissions when prompted by `drive.mount('/content/drive')`.
3. **Section 4 (Discovery & Cache):** Automatically unpacks audio clips into fast local Colab ephemeral storage (`/content/osai_cache/audio`).
4. **Section 5–6 (Metadata & Leakage Audit):** Performs an audit of the train/test splits.
5. **Section 7–8 (EDA & Preprocessing):** Visualizes waveforms, mel-spectrograms, and interactive audio players.
6. **Section 9–10 (YAMNet & Embeddings):** Loads YAMNet from TensorFlow Hub and extracts the 1,024-dimensional feature embeddings.
7. **Section 11–12 (Model Training):** Trains the Logistic Regression baseline and the Keras neural classification head with Early Stopping.
8. **Section 13 (Threshold Selection):** Sweeps decision thresholds to maximize Recall while controlling False Alarms.
9. **Section 14 (Test Evaluation):** Evaluates performance on the held-out test vehicles.
10. **Section 15–16 (Export & Verification):** Saves the deployable models and runs sample inference verification.

---

## 4. Dataset Integrity & Data Leakage Analysis

### The Critical Finding: Session & Recording Leakage
HornBase filenames encode vehicle identities and recording sessions:
* `C_10_A_L.wav`: Car 10, Location A, Long horn burst.
* `C_10_A_L_.wav`: Trailing underscore indicates a sibling slice from the **exact same acoustic event**.
* `J_1` through `J_10`: 10 distinct Jeeps.
* `C_1` through `C_10`: 10 distinct Cars.

### Leakage Audit of the Author's Original Split:
* **Overlapping Vehicle Sessions:** 20 out of 20 (100% overlap).
* **Identical Horn Stems Shared across Train and Test:** 93 shared burst stems.
* **Scientific Impact:** Randomly splitting slices across train and test allows the classifier to memorize specific acoustic environments and vehicle body resonances rather than general horn characteristics.

### Solution: The Dual-Split Benchmark
The notebook provides both evaluation paths:
1. **Split A (Author Benchmark):** Preserves `hornbase_train.csv` (756 clips) and `hornbase_test.csv` (324 clips) for direct comparison with published literature.
2. **Split B (Group-Aware Vehicle Holdout):** Uses `GroupShuffleSplit` on `vehicle_session`. Entire vehicles (e.g. `C_8`, `C_9`, `C_10`, `J_8`, `J_9`, `J_10`) are strictly withheld into the test set. The model is evaluated on horns it has never heard before.

---

## 5. Threshold Selection & Evaluation Metrics

In an assistive driving system, **Recall (True Positive Rate) is prioritized over Precision**:
* **False Negative (Missed Horn):** A high-risk hazard—the deaf driver is not alerted to an approaching or warning vehicle.
* **False Positive (False Alarm):** A low-to-moderate inconvenience—a non-critical sound flashes briefly on the HUD.

### Operating Metrics Evaluated:
* **Accuracy:** Overall correctness across balanced test classes.
* **Recall / True Positive Rate:** Percentage of vehicle horns successfully flagged.
* **Precision:** Ratio of true horns to total triggered alerts.
* **Specificity / True Negative Rate:** Ability to ignore ambient traffic, engine noise, and road rumble.
* **False Alarm Rate (FPR):** $1 - \text{Specificity}$.
* **False Negative Rate (FNR):** $1 - \text{Recall}$.
* **ROC-AUC & PR-AUC:** Area under ROC and Precision-Recall curves.

The operating threshold $\tau$ is chosen on the **validation set** to achieve $\ge 92\text{--}95\%$ Horn Recall before evaluating the held-out test set.

---

## 6. Generated Model Artifacts

At the conclusion of notebook execution, the following files are saved to Google Drive at `/content/drive/MyDrive/OSAI/models/`:

| Artifact | Format | Description |
| :--- | :--- | :--- |
| `osai_horn_head.tflite` | TFLite Binary | Optimized, quantized neural classification head for low-latency edge inference (~150 KB). |
| `osai_horn_head.keras` | Keras v3 Model | Standard Keras model file containing architecture, weights, and optimizer state. |
| `osai_horn_yamnet_savedmodel/` | TF SavedModel | Complete end-to-end inference graph (Audio Waveform $\rightarrow$ YAMNet $\rightarrow$ Prediction). |
| `model_metadata.json` | JSON | Model version, operating threshold ($\tau$), input specs (16 kHz mono), provenance, and test metrics. |

---

## 7. How to Integrate the Trained Model into the OSAI Backend

Once you have executed the notebook in Google Colab and generated the model artifacts:

### Step 1: Copy Artifacts to Local Project
Copy `osai_horn_head.tflite` (or `osai_horn_head.keras`) and `model_metadata.json` into the project workspace:
```bash
cp /path/to/downloaded/osai_horn_head.tflite "models/"
cp /path/to/downloaded/model_metadata.json "models/"
```

### Step 2: Implement the Production Classifier
In [`backend/app/audio/classifier.py`](../backend/app/audio/classifier.py), replace `PlaceholderClassifier` with a lightweight runtime implementation (e.g., using `tflite_runtime` or `tensorflow.lite`):

```python
import json
import numpy as np
import tflite_runtime.interpreter as tflite
from backend.app.audio.classifier import BaseClassifier
from backend.app.schemas.event import SoundClass

class TFLiteHornClassifier(BaseClassifier):
    def __init__(self, model_path: str = "models/osai_horn_head.tflite", metadata_path: str = "models/model_metadata.json"):
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        with open(metadata_path) as f:
            self.metadata = json.load(f)
        self.threshold = self.metadata.get("decision_threshold", 0.5)

    @property
    def name(self) -> str:
        return f"OSAI-YAMNet-Horn-TFLite v{self.metadata.get('version', '1.0.0')}"

    @property
    def is_available(self) -> bool:
        return True

    def classify(self, embedding_1024: np.ndarray) -> tuple[SoundClass, float]:
        # Run TFLite inference on 1024-dim embedding
        self.interpreter.set_tensor(self.input_details[0]['index'], embedding_1024.astype(np.float32))
        self.interpreter.invoke()
        prob = float(self.interpreter.get_tensor(self.output_details[0]['index'])[0, 0])
        
        sound_class: SoundClass = "horn" if prob >= self.threshold else "other"
        return sound_class, prob
```

### Step 3: Verify HUD Diagnostics
Restart the backend:
```bash
backend/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **[http://localhost:5173](http://localhost:5173)**. The **Diagnostics Panel** will update automatically to reflect that the real AI classifier model is active and loaded!

---

## 8. Research Limitations & Future Milestones

1. **Binary Model vs. Multi-Class:** This model is trained strictly on **Horn vs. Other (Traffic Noise)**. Emergency vehicle sirens are not yet isolated as a distinct class; Phase 2 Milestone B will add siren recordings from UrbanSound8K / ESC-50.
2. **Direction Independence:** Sound classification uses single-channel (mono) audio and does not determine direction. Direction of arrival is handled independently by the multi-microphone array GCC-PHAT engine (`docs/hardware-integration.md`).
3. **In-Cabin Attenuation:** Vehicle windshields and door seals attenuate high frequencies (above 2 kHz). Real vehicle road testing with in-cabin microphones will determine if fine-tuning YAMNet's upper layers is required.
