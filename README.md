# Facial Expression Recognition: 3 Models Side by Side

**ROB311 – TD4 (ENSTA Paris), Methods for Facial Expression Detection**

A Gradio interface that takes a webcam frame or an uploaded image, detects the face and shows the predictions of **three models side by side**. For each model it shows the predicted emotion, the **confidence** and the **latency** (ms).

| # | Model | Features | Classifier |
|---|---|---|---|
| 1 | **LBP + KNN** | Local Binary Patterns (4×4 grid, 256-bin histograms → 4096 values) | k-Nearest Neighbors (k = 7) |
| 2 | **HOG + SVM** | Histogram of Oriented Gradients (8×8 cells, 2×2 blocks, 9 orientations → 900 values) | Linear SVM (one-vs-rest), calibrated |
| 3 | **mini-Xception** | learned by the CNN | Pretrained convolutional neural network |

Classes (FER-2013): `0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral`

---

## Pipeline (per frame)

```
image / webcam frame
  → grayscale
  → face detection (OpenCV Haar Cascade, largest face)
  → crop with 15% margin
  → resize (48×48 for LBP/HOG, 64×64 for mini-Xception)
  → run the 3 models
  → display label, confidence and latency (ms) for each
```

---

## Results

### Accuracy and latency

Accuracy was measured on the FER-2013 **PrivateTest** split (3,589 images). Latency is the mean and median over **50 test images × 5 repetitions**, after warm-up. It covers each model's own work on an already-cropped face: resizing, feature extraction and prediction. **Face detection (Haar Cascade) is not included**, because FER-2013 images are already cropped faces. In the live interface, detection adds a cost shared by all three models.

Hardware: Intel Core i7-11800H (CPU only; TensorFlow has no native GPU support on Windows), Windows 11, Python 3.11.

| Model | Mean latency (ms) | Median latency (ms) | Accuracy (50 images) | Accuracy (full test set) |
|---|---|---|---|---|
| LBP + KNN (k = 7) | 124.3 | 122.6 | 44% | 41.7% |
| HOG + SVM (C = 0.01) | 5.4 | 5.3 | 38% | 43.4% |
| mini-Xception | **3.8** | **3.6** | **76%** | **65.5%** |

Accuracy on 50 images has high variance, since each image accounts for 2 percentage points. The full test set column is the reliable measure.

### Main observations

- **The CNN wins on both accuracy and speed.** mini-Xception reaches 65.5%, in line with the ~66% reported for this model. The classical methods stay at 42–43%, which is typical for hand-crafted features on FER-2013.
- **KNN is ~30× slower than the others.** At each prediction it compares the input with all 28,709 stored training vectors of 4,096 values. The CNN and the SVM only do a fixed amount of computation per image.
- **Calling the CNN through `tf.function` matters for latency.** For a single image, a direct eager call took ~43 ms and the compiled `tf.function` took ~4.5 ms (median of 30 runs).
- **Confidence means different things for each model.** With 7 classes, chance level is ~14%, so an SVM answer at 24% means "uncertain".
    - **KNN:** the fraction of the k neighbors that voted for the class. It is quantized in steps of 1/k (~14.3% for k = 7).
    - **SVM:** probabilities calibrated with `CalibratedClassifierCV`.
    - **CNN:** softmax output.
- **The CNN mostly confuses Sad ↔ Neutral and Fear ↔ Sad/Angry.** Happy is the easiest class (~87% recall). These patterns are visible in its confusion matrix on the test set.
- **On the webcam, the classical models degrade more than the CNN.** LBP and HOG use a fixed spatial grid, which assumes the eyes are in the top cells and the mouth in the bottom ones. FER-2013 images are aligned this way, but Haar Cascade crops vary in scale and position. Convolutions are translation-equivariant and pooling adds local invariance, so the CNN is more tolerant to imperfect bounding boxes.

### Design decisions

- **k = 7 instead of k = 1 for KNN.** On validation, k = 1 scored best (45.9%, vs 40.5% for k = 7). However, **~8% of the PublicTest/PrivateTest images are pixel-identical duplicates of training images**, and k = 1 benefits directly from this leakage. Its confidence is also always 100% (one vote out of one). We chose k = 7 (41.7% on test) to get a meaningful confidence score.
- **LBP with 256 bins (`method="default"`)**, as in the course slides. A uniform-pattern variant (`nri_uniform`, 59 bins → 944 values) would make the KNN smaller and faster. It has not been evaluated here.
- **StandardScaler only for the SVM.** LBP histograms are already normalized (each sums to 1), so the KNN works directly on them. The SVM benefits from scaling for convergence.
- **Hyperparameters were chosen on PublicTest** (validation), and **PrivateTest** was used only for the final numbers.
- **Pretrained mini-Xception** from [oarriaga/face_classification](https://github.com/oarriaga/face_classification) (`fer2013_mini_XCEPTION.102-0.66.hdf5`). It expects 64×64 grayscale input scaled to [-1, 1], and it loads directly in Keras 3.

---

## Installation

Tested with **Python 3.11**. Very recent Python versions (e.g. 3.14) may not have TensorFlow packages yet. On Windows, TensorFlow runs on CPU only.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/Mac:  source .venv/bin/activate
pip install -r requirements.txt
```

> ⚠️ **OpenCV must be 4.x** (`opencv-python<5`, pinned to 4.14 in `requirements.txt`). OpenCV 5.0 removed `CascadeClassifier` (Haar Cascade) from the main package.

**Data and models:**

1. **Dataset (not in the repository):** create a `data/` folder, download `fer2013.csv` from Kaggle ([deadskull7/fer2013](https://www.kaggle.com/datasets/deadskull7/fer2013)) and place it there.
2. **Classical models (not in the repository):** `models/*.joblib` must be generated with `train_classic.py`. The KNN file is ~940 MB, too large for GitHub.
3. **mini-Xception weights (included):** `models/fer2013_mini_XCEPTION.102-0.66.hdf5`. They can also be downloaded from the oarriaga repository.

> ⚠️ `app.py` and `benchmark.py` load the `.joblib` files at startup. On a fresh clone, **run `train_classic.py` first** (or use `run_all.sh`, which does it automatically). Otherwise you get a `FileNotFoundError`.

---

## Usage

All in one (Git Bash on Windows, or any shell on Linux/Mac):
```bash
./run_all.sh
```
This trains the classical models (only if `models/*.joblib` is missing), runs the benchmark and opens the interface.

Or step by step:
```bash
python train_classic.py   # trains LBP+KNN and HOG+SVM, prints validation/test accuracy (several minutes, do not interrupt)
python benchmark.py       # latency/accuracy table → results.csv, results.md
python app.py             # opens the Gradio interface in the browser
```

In the interface, take a webcam snapshot or upload an image, then click **Analisar** ("Analyze"). The interface displays emotion labels in Portuguese: Raiva = Angry, Nojo = Disgust, Medo = Fear, Feliz = Happy, Triste = Sad, Surpresa = Surprise, Neutro = Neutral.

---

## Project structure

```
├── app.py              # Gradio interface (face detection + 3 predictions side by side)
├── predict.py          # loads the 3 models once, predict_all(face) → label, confidence, ms
├── features.py         # LBP and HOG feature extraction (shared by training and inference)
├── train_classic.py    # trains LBP+KNN and HOG+SVM, selects k and C on validation
├── benchmark.py        # latency (mean/median) and accuracy on 50 test images
├── run_all.sh          # runs train → benchmark → app
├── TD4.py              # exploration: data loading and pretrained CNN evaluation
├── results.csv / .md   # benchmark output
├── requirements.txt
└── models/             # mini-Xception weights (+ generated .joblib files)
```

---

## Credits

- Dataset: FER-2013 (Goodfellow et al., *Challenges in Representation Learning*, ICML 2013 workshop).
- mini-Xception: Arriaga, Valdenegro-Toro & Plöger, *Real-time Convolutional Neural Networks for Emotion and Gender Classification* (2017). Weights from [oarriaga/face_classification](https://github.com/oarriaga/face_classification).
- Course: ROB311, Prof. Adriana Tapus and Juan Jose Garcia Cardenas, ENSTA Paris.
