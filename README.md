# COS30049 Assignment 2 — Group 5 (HCMC1_5)

This repository contains our **COS30049 – Assignment 2** submission (Group 5). The project builds a **two-layer / multi-modal security classifier** that can make predictions from:

- **Text** (e.g., email / SMS message content)
- **URL strings**
- **File features** (malware/benign classification from extracted PE features)

The workflow is implemented primarily in **Jupyter notebooks** for preprocessing and training, and **Python utilities** for prediction/inference.

---

## Table of Contents

- [1. Repository Structure](#1-repository-structure)
- [2. Dataset(s)](#2-datasets)
- [3. Environment Setup](#3-environment-setup)
  - [3.1 Prerequisites](#31-prerequisites)
  - [3.2 Create Virtual Environment](#32-create-virtual-environment)
  - [3.3 Install Dependencies](#33-install-dependencies)
  - [3.4 Start Jupyter](#34-start-jupyter)
- [4. End-to-End Workflow (Recommended Order)](#4-end-to-end-workflow-recommended-order)
- [5. Data Preprocessing (How to Reproduce)](#5-data-preprocessing-how-to-reproduce)
- [6. Model Training (How to Reproduce)](#6-model-training-how-to-reproduce)
  - [6.1 Training Outputs / Artifacts](#61-training-outputs--artifacts)
- [7. Prediction / Inference Guide](#7-prediction--inference-guide)
  - [7.1 Predict from Text](#71-predict-from-text)
  - [7.2 Predict from URL](#72-predict-from-url)
  - [7.3 Predict from File Features](#73-predict-from-file-features)
  - [7.4 Notebook Demo (Chatbot / UI)](#74-notebook-demo-chatbot--ui)
- [8. Troubleshooting](#8-troubleshooting)

---

## 1. Repository Structure

High-level layout:

```
.
├── dataset/                 # Raw datasets (CSV, etc.)
├── preprocess_data/         # Preprocessing notebooks (D1–D4)
├── preprocessed_df/         # Preprocessed outputs produced by preprocessing notebooks
├── training_model/          # Training notebooks (organized by level)
├── checkpoint/              # Saved models/vectorizers/scalers/selectors (artifacts)
├── utils/                   # Inference utilities (predict_text/url/file)
├── main.ipynb               # Main workflow notebook (end-to-end)
├── chatbot_usage.ipynb      # Chatbot / usage demo notebook
└── two_layer_prediction.ipynb
```

**Key notebooks**

- `preprocess_data/data_preprocessed_D{1..4}.ipynb`:
  - D1/D2: spam/ham text datasets
  - D3: URL dataset
  - D4: malware file dataset
- `training_model/level*/`:
  - Training notebooks for each level/task
- `main.ipynb`:
  - End-to-end workflow (typical “main entry point”)
- `two_layer_prediction.ipynb`:
  - Demonstrates the two-layer decision flow
- `chatbot_usage.ipynb`:
  - Demonstrates how to interact with the trained models

**Key Python utilities**

- `utils/predict_text.py`: text feature extraction + model prediction helpers
- `utils/predict_url.py`: URL feature extraction + model prediction helpers
- `utils/predict_file.py`: file feature extraction + model prediction helpers
- `utils/tokenizer.py`: tokenization + helper utilities

---

## 2. Dataset(s)

All datasets are stored under `dataset/`. Your exact dataset files may differ depending on the course-provided materials; the repository references these (update paths if you renamed files):

- `dataset/Dataset_Spam_Silvia.csv` — spam/ham text dataset (email/SMS-style text)
- `dataset/dataset2.csv` — additional spam/ham text dataset
- `dataset/D3_url_dataset.csv` — URL dataset (benign/malicious URLs with engineered features)
- `dataset/chatbot_dataset/` — chatbot demo dataset (if used by the notebook)
- `dataset/testdataset/` — any evaluation/test samples used in notebooks

**How datasets connect to the model**

- **Text datasets (D1/D2)** → preprocessing produces cleaned text + labels → training produces text classifiers and saves `tfidf_vectorizer` + model artifact(s).
- **URL dataset (D3)** → preprocessing generates URL feature table → training saves scaler/vectorizer (if used) + URL model.
- **File dataset (D4)** → preprocessing extracts/cleans file features → training saves selectors/scalers + file model.

---

## 3. Environment Setup

### 3.1 Prerequisites

- **Python 3.10+** (recommended: 3.12/3.13)
- `pip` or `pip3`
- Jupyter (Notebook or Lab)
- Libraries in `requirements.txt`

### 3.2 Create Virtual Environment

You can set up the environment using either **Python venv** (option A) or **Anaconda/Conda** (option B).

#### Option A — Python venv

From the repository root:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

#### Option B — Anaconda / Conda

1) Create a new conda environment (choose a name you like):

```bash
conda create -n cos30049-a2 python=3.12 -y
```
or

```bash
conda create -n cos30049-a2 python=3.13 -y
```

2) Activate it:

```bash
conda activate cos30049-a2
```

3) (Recommended) Ensure Jupyter uses this environment as a kernel:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name cos30049-a2 --display-name "Python (cos30049-a2)"
```

Then select the **Python (cos30049-a2)** kernel when opening the notebooks.

> Note: If you are using Anaconda Navigator / VSCode, you can also select the interpreter/kernel from the UI.

or use extensions in VSCode to run notebooks

### 3.3 Install Dependencies

Install requirements:

```bash
pip install -r requirements.txt
```

If your environment requires Jupyter explicitly:

```bash
pip install jupyter
```

### 3.4 Start Jupyter

```bash
jupyter notebook
# or
jupyter lab
```

Then open the notebooks described in sections 4–7.

---

## 4. End-to-End Workflow (Recommended Order)

To fully reproduce results from raw data to trained models follow:

1. **Preprocess datasets** (Section 5)
2. **Train models** (Section 6)
3. **Run prediction demos** (Section 7)

If you only want to *use* the trained model artifacts (and `checkpoint/` already contains models), you can skip directly to **Section 7**.

---

## 5. Data Preprocessing (How to Reproduce)

Preprocessing notebooks are located in `preprocess_data/`. Run them in order (or run the ones relevant to your input type).

### 5.1 Run preprocessing notebooks

Open and run:

- `preprocess_data/data_preprocessed_D1.ipynb`
- `preprocess_data/data_preprocessed_D2.ipynb`
- `preprocess_data/data_preprocessed_D3.ipynb`
- `preprocess_data/data_preprocessed_D4.ipynb`

Each notebook typically:

- loads raw dataset(s) from `dataset/`
- cleans/engineers features
- saves processed outputs into `preprocessed_df/`

### 5.2 Expected outputs

After preprocessing, you should see new/updated files in `preprocessed_df/` (names depend on the notebook). These are the inputs consumed by the training notebooks.

---

## 6. Model Training (How to Reproduce)

Training notebooks are stored under `training_model/` and are grouped by “level”.

### 6.1 Train Level Models

Run the notebooks inside:

- `training_model/level1/`
- `training_model/level2/`
- `training_model/level3/`
- `training_model/level4/`

In general, each training notebook follows this pattern:

1. Load a preprocessed dataframe from `preprocessed_df/`
2. Split into train/validation/test (or use CV)
3. Train a model (classification/regression depending on level)
4. Evaluate metrics
5. Save artifacts into `checkpoint/`

> Notes on parameters:
> - The notebooks define hyperparameters in the training cells (e.g., model type, regularization strength, thresholds).
> - To reproduce identical results, keep `random_state` fixed wherever present.

### 6.2 Training Outputs / Artifacts

Trained artifacts are saved under `checkpoint/`. Common components include:

- `tfidf_vectorizer` (text)
- `model` (classifier/regressor)
- `scaler` (URL/file numeric features)
- `selector` / `drop_cols` (feature selection / column alignment)

These artifacts are loaded by the code in `utils/` for prediction.

---

## 7. Prediction / Inference Guide

You can perform predictions either:

- via the provided **notebooks** (recommended for marking/demo), or
- by importing and using the **Python utilities** in `utils/`.

> Important: prediction requires the corresponding trained artifacts to exist in `checkpoint/`. If they do not exist, complete **Section 6** first.

### 7.1 Predict from Text

Use the utilities in `utils/predict_text.py`.

Example (Python):

```python
from utils.predict_text import predict_text

sample = "Congratulations! You have won a prize. Click now to claim."
result = predict_text(sample)
print(result)
```

### 7.2 Predict from URL

Example (Python):

```python
from utils.predict_url import predict_url

url = "http://example.com/login/verify"
result = predict_url(url)
print(result)
```

### 7.3 Predict from File Features

Example (Python):

```python
from utils.predict_file import predict_file

# Depending on your implementation, this may take a file path or pre-extracted features.
# If it requires a path:
path = "dataset/testdataset/sample.exe"
result = predict_file(path)
print(result)
```

### 7.4 Notebook Demo (Chatbot / UI)

For a demonstration-oriented flow (used in presentations / marking), open and run:

- `two_layer_prediction.ipynb`
- `chatbot_usage.ipynb`

These notebooks show how the different modality models are combined in a two-layer prediction pipeline.

---

## 8. Troubleshooting

### 8.1 Jupyter kernel cannot find installed packages

Make sure you activated the environment **before** starting Jupyter:

```bash
source .venv/bin/activate
jupyter notebook
```

### 8.2 Missing model files under `checkpoint/`

If prediction fails with missing file errors, you likely have not run the training notebooks yet. Follow **Section 6** and confirm that `checkpoint/` contains artifacts.

### 8.3 Version / dependency issues

If you see errors from `numpy`, `scikit-learn`, or other ML packages, recreate the environment:

```bash
deactivate
rm -rf .venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
