# 🫁 Respiratory Sound Analysis

> Master's Thesis — Work in Progress

Research project for my Master's thesis at **AGH University of Krakow**.

## 🎓 Thesis

**Digital Phenotyping of Respiratory Diseases Using Acoustic Signal Analysis and Machine Learning Methods**

The project focuses on analyzing respiratory sounds and evaluating the use of acoustic features and machine learning methods for distinguishing healthy recordings from recordings associated with respiratory diseases such as asthma, COPD and pneumonia.

The long-term goal is to develop a **portable device capable of recording and analyzing respiratory sounds**, using commonly available acoustic sensors such as a microphone, without the need for an electronic stethoscope.

## 📊 Dataset

Currently using:

**Asthma Detection Dataset Version 2**

[Kaggle Dataset](https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2)

## 🔍 Exploratory Data Analysis

See [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb).

Dataset: 1,211 recordings across 5 classes (`asthma`, `Bronchial`, `copd`, `healthy`, `pneumonia`).

**Key finding:** sample rates are inconsistent across the dataset (707 recordings at 44,100 Hz, 504 at 4,000 Hz) and strongly tied to the label — all `healthy` recordings are 44.1 kHz, ~91% of `asthma` recordings are 4 kHz. The dataset merges several sources (Fraiwan et al. database, ICBHI 2017, the authors' own recordings), so a model could learn the recording source instead of the pathology.

## 🔧 Preprocessing

See [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) and [`src/preprocessing.py`](src/preprocessing.py).

```bash
python -m src.preprocessing   # writes data/interim/audio_4k/ and data/processed/dataset_4k.csv
```

- resample **down** to 4 kHz (lowest rate in the data), band-pass 50–1800 Hz, RMS normalisation
- 12 exact duplicate recordings removed (some under different patient IDs), 3 files < 1.5 s removed → 1,196 recordings
- patient groups (label + patient ID, merged across duplicates) → leakage-free stratified train/test split + 5 grouped CV folds
- **control experiment:** the recording source is still predictable with ~95% balanced accuracy after preprocessing (even within a single class), so results must be reported per source

## 🚀 Getting Started

```bash
git clone https://github.com/k4rol4j/Digital-Phenotyping-of-Respiratory-Diseases-Using-Acoustic-Signal-Analysis-and-Machine-Learning.git
cd Digital-Phenotyping-of-Respiratory-Diseases-Using-Acoustic-Signal-Analysis-and-Machine-Learning
pip install -r requirements.txt
```

Download the [dataset](https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2) from Kaggle and place it under `data/raw/` (not tracked in git — see `.gitignore`), then run the notebook.

## 🚧 Status

- [x] Research topic selected
- [x] Initial dataset selected
- [x] Data exploration
- [x] Signal preprocessing (resampling, filtering, duplicate removal, patient-level split)
- [ ] Feature extraction
- [ ] Machine learning experiments
- [ ] Model evaluation
- [ ] Device implementation

## 👩‍💻 Author

**Karola Jędryczka**  
AGH University of Krakow

[GitHub](https://github.com/k4rol4j)
