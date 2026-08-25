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

**Key finding:** sample rates are inconsistent across the dataset (707 recordings at 44,100 Hz, 504 at 4,000 Hz) — this needs to be normalized (resampling) before feature extraction/model training, otherwise a model could learn to distinguish sample rate artifacts instead of actual pathology.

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
- [ ] Signal preprocessing (resampling to a common sample rate)
- [ ] Feature extraction
- [ ] Machine learning experiments
- [ ] Model evaluation
- [ ] Device implementation

## 👩‍💻 Author

**Karola Jędryczka**  
AGH University of Krakow

[GitHub](https://github.com/k4rol4j)
