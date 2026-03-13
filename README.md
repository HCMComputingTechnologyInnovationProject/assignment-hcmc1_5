# assignment-hcmc1_5

> **Project:** (one-line description)
> 
> Example: “Multi-modal security classification (text / URL / file) with notebooks for preprocessing and training.”

## Table of Contents
- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Datasets](#datasets)
- [Setup](#setup)
  - [Prerequisites](#prerequisites)
  - [Install](#install)
- [Quick Start](#quick-start)
  - [Run Notebooks](#run-notebooks)
  - [Use Utilities (Python)](#use-utilities-python)
- [Modeling & Training](#modeling--training)
- [Checkpoints / Artifacts](#checkpoints--artifacts)
- [Configuration](#configuration)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Overview
Describe:
- What problem this repository solves.
- What inputs are supported (e.g., **text**, **URLs**, **PE files**).
- What the outputs mean (e.g., `0 = benign`, `1 = malicious/spam`) and any thresholds.
- What notebooks are the “main entry points”.

**Status:** (draft / WIP / stable)

## Repository Structure
High-level layout (update as needed):

```text
.
├── dataset/                 # Raw datasets (CSV, etc.)
├── preprocess_data/         # Preprocessing notebooks (D1–D4)
├── preprocessed_df/         # Preprocessed outputs
├── training_model/          # Training notebooks by levels
├── checkpoint/              # Saved models/vectorizers/scalers/selectors
├── utils/                   # Inference utilities
├── main.ipynb               # Main workflow notebook
├── chatbot_usage.ipynb      # Chatbot demo/usage
└── two_layer_prediction.ipynb
```

### Key Notebooks
- `main.ipynb`: (what it does)
- `chatbot_usage.ipynb`: (what it does)
- `two_layer_prediction.ipynb`: (what it does)
- `preprocess_data/data_preprocessed_D{1..4}.ipynb`: (what each dataset corresponds to)
- `training_model/level{1..4}/`: (what each level trains)

### Key Python Utilities
- `utils/predict_text.py`: text feature extraction + voting/boosting helpers.
- `utils/predict_url.py`: URL feature extraction + prediction.
- `utils/predict_file.py`: PE file feature extraction (EMBER) + prediction.
- `utils/tokenizer.py`: tokenization + simple text generation utilities.

## Datasets
List the datasets you used and what they contain.

- `dataset/Dataset_Spam_Silvia.csv`: (describe columns/label)
- `dataset/dataset2.csv`: (describe)
- `dataset/D3_url_dataset.csv`: (describe)
- `dataset/chatbot_dataset/`: (describe)
- `dataset/testdataset/`: (describe)

### Data Notes
- Licensing / source links:
- Expected label format:
- Class balance / known issues:

## Setup

### Prerequisites
- Python: (e.g., `3.10+`)
- (Optional) Jupyter Lab/Notebook
- OS: (macOS/Linux/Windows)

If you use file/PE prediction:
- `lief`, `pefile`, `ember` (may require platform-specific setup)

### Install
Create and activate a virtual environment, then install dependencies.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

> If you don’t have `requirements.txt`, add one (recommended) or document the packages in this section.

## Quick Start

### Run Notebooks
```bash
jupyter lab
# or
jupyter notebook
```
Suggested order:
1. Preprocess: `preprocess_data/data_preprocessed_D*.ipynb`
2. Train: `training_model/level*/...`
3. Evaluate / demo: `main.ipynb`, `two_layer_prediction.ipynb`, `chatbot_usage.ipynb`

### Use Utilities (Python)

#### Predict Text
```python
from utils.predict_text import predict_voting, predict_boosting

# checkpoint should contain: tfidf_vectorizer, model (or model1/2/3), threshold, etc.
# checkpoint = ...  # load from checkpoint/ using joblib/pickle

text = "Congratulations! Click here to claim your free prize!!!"
label = predict_voting(text, checkpoint)
print(label)
```

#### Predict URL
```python
from utils.predict_url import predict_url

# model, scaler, tfidf = ...  # load artifacts
pred, score = predict_url("https://example.com/path?q=1", model, scaler=scaler, tfidf=tfidf)
print(pred, score)
```

#### Predict File (PE)
```python
from utils.predict_file import predict_file

# model, selector, drop_cols, scaler = ...  # load artifacts
pred, prob = predict_file("/path/to/file.exe", model, selector, drop_cols, scaler, threshold=0.67)
print(pred, prob)
```

## Modeling & Training
Document:
- Feature engineering (TF-IDF + numeric features for text; numeric + TF-IDF for URL; EMBER features for PE files).
- Algorithms used (e.g., Logistic Regression, VotingClassifier, boosting/stacking).
- Threshold policy (e.g., default 0.67, per-task overrides).
- How to reproduce training (which notebook, which parameters).

## Checkpoints / Artifacts
Describe what’s stored in `checkpoint/` and how to load it.

- Naming conventions:
- Format: `joblib` / `pickle` / `pt`
- Required keys in checkpoint dicts (examples):
  - Text: `tfidf_vectorizer`, `model`, `threshold`
  - Boosting: `model1`, `model2`, `model3`, `weights`, `threshold`
  - URL: `model`, `scaler`, `tfidf`
  - File: `model`, `selector`, `drop_cols`, `scaler`

## Configuration
- Paths (datasets, checkpoints)
- Hyperparameters
- Random seeds

If you use environment variables, list them here:

```bash
# EXAMPLE
export CHECKPOINT_DIR=checkpoint
```

## Results
Include tables/figures:
- Metrics (accuracy, precision, recall, F1, ROC-AUC)
- Confusion matrix
- Notes on generalization

## Troubleshooting
Common issues and fixes:
- `ember/lief` install errors on your OS
- NumPy / sklearn compatibility issues
- Missing checkpoint files / wrong artifact keys

## Roadmap
- [ ] Add `requirements.txt`
- [ ] Add CLI entry points for predictions
- [ ] Add tests for `utils/*`
- [ ] Add dataset documentation & sources

## Contributing
Explain how others can contribute.

```bash
# create a branch
git checkout -b feature/my-change
```

## License
Specify the license (MIT/Apache-2.0/etc.).

## Acknowledgements
- Data sources
- Libraries (scikit-learn, ember, lief, pefile, tldextract, etc.)
