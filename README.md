# 🫁 Respiratory Sound Analysis

> Master's Thesis — Work in Progress

Research project for my Master's thesis at **AGH University of Krakow**.

## 🎓 Thesis

**Digital Phenotyping of Respiratory Diseases Using Acoustic Signal Analysis and Machine Learning Methods**

The project focuses on analyzing respiratory sounds and evaluating the use of acoustic features and machine learning methods for distinguishing healthy recordings from recordings associated with respiratory diseases such as asthma, COPD and pneumonia.

The long-term goal is to develop a **portable device capable of recording and analyzing respiratory sounds**, using commonly available acoustic sensors such as a microphone, without the need for an electronic stethoscope.

## 📊 Datasets

### Main: Coswara (phone / computer microphone, recorded at home)

[Coswara](https://github.com/iiscleap/Coswara-Data) — Bhattacharya et al., *Scientific Data* 2023, [doi:10.1038/s41597-023-02266-0](https://doi.org/10.1038/s41597-023-02266-0), CC BY 4.0.

Crowdsourced 2020–2022 through a web app: participants recorded breathing, cough and speech **with their own devices at home**. Collected for COVID-19 research, but the metadata also includes self-reported **pre-existing conditions** (asthma, chronic lung disease incl. COPD, pneumonia). This project uses COVID-19 as **one of several** respiratory conditions.

Subset used (`scripts/prepare_coswara.py`):

| group | participants | note |
|---|---|---|
| COVID-19 (symptomatic) | 562 | 591 with COVID flag; asymptomatic cases not used |
| asthma | 102 | 131 with asthma flag |
| chronic lung disease (CLD) | 14 | 42 with CLD flag |
| pneumonia | 14 | 43 with pneumonia flag |
| more than one condition | 54 | |
| healthy controls | 547 | matched on recording year × age band × sex (2 per case where available) |

After quality filtering: 4,406 recordings from 1,229 participants. Known limitations: conditions are self-reported; COVID-19 cases were recorded mostly in 2021–2022, when fewer healthy volunteers took part (residual year imbalance).

Sounds: breathing (deep, shallow) and cough (heavy, shallow), resampled to 16 kHz.

### Reference: Asthma Detection Dataset v2 (stethoscope)

[Kaggle](https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2). According to the author's own description (`Des.txt`) it is built mostly from **stethoscope** databases — ICBHI 2017 and Fraiwan et al. 2021 ([doi:10.1016/j.bbe.2020.11.003](https://doi.org/10.1016/j.bbe.2020.11.003)) — so it does not match the scope of the thesis (no electronic stethoscope). Notebooks 01–02 document its analysis; it may serve as a stethoscope reference.

## 📓 Notebooks

| notebook | content |
|---|---|
| `01_data_exploration` | EDA of the Kaggle data: sample rate tied to the label (all healthy = 44.1 kHz, ~91% asthma = 4 kHz) |
| `02_preprocessing` | Kaggle preprocessing: 4 kHz, band-pass, duplicates, patient-level split; **source still detectable with ~95% accuracy** → strong shortcut risk |
| `03_coswara_eda` | Coswara subset: groups, demographics, recording conditions, quality labels, examples |
| `04_coswara_preprocessing` | quality filtering, high-pass 50 Hz + RMS normalisation, participant-level split; device (sample rate) detection ≈ chance; device mix equal across groups except COVID-19 (≈100% 48 kHz) |
| `05_coswara_baseline` | MFCC + spectral features, LogReg / SVM / RF, participant-level CV + held-out test, demographics- and date-only baselines, month-balanced check (see results below) |

## 📈 First results (baseline, Coswara)

Participant-level ROC AUC (0.5 = chance). CV = 5-fold cross-validation on training participants; test = held-out participants (95% bootstrap CI).

| task | audio (CV) | audio (test) | date only (CV) | audio, month-balanced (CV) |
|---|---|---|---|---|
| asthma vs healthy | 0.60 | 0.55 (0.40–0.68) | 0.55 | 0.54–0.58 |
| COVID-19 vs healthy | 0.80 | 0.85 (0.79–0.89) | 0.92 | 0.72–0.73 |
| any condition vs healthy | 0.76 | 0.82 (0.76–0.87) | 0.85 | 0.64–0.68 |
| asthma vs COVID-19 | 0.75 | 0.81 (0.70–0.90) | 0.91 | ≈ 0.5 |

Key observation: the **recording date** alone is a strong predictor for COVID-19 (pandemic waves), and audio partly encodes the recording period (AUC ≈ 0.67 among healthy participants). After balancing groups per calendar month, COVID-19 remains detectable from audio (AUC ≈ 0.72), asthma-vs-COVID drops to chance, and asthma-vs-healthy stays weak.

## 🚀 Getting Started

```bash
git clone https://github.com/k4rol4j/Digital-Phenotyping-of-Respiratory-Diseases-Using-Acoustic-Signal-Analysis-and-Machine-Learning.git
cd Digital-Phenotyping-of-Respiratory-Diseases-Using-Acoustic-Signal-Analysis-and-Machine-Learning
pip install -r requirements.txt
```

Coswara subset (needs ~13 GB for the full Coswara clone; the subset itself is ~520 MB):

```bash
git clone --depth 1 https://github.com/iiscleap/Coswara-Data ../Coswara-Data
python scripts/prepare_coswara.py --coswara-dir ../Coswara-Data   # -> data/raw/coswara/
python -m src.coswara                                               # -> data/interim/coswara_16k/, data/processed/coswara_recordings.csv
python -m src.features                                              # -> data/processed/coswara_features.csv
```

Kaggle data: download from Kaggle into `data/raw/`, then `python -m src.preprocessing`.

`data/raw/` and `data/interim/` are not tracked in git.

## 🚧 Status

- [x] Research topic selected
- [x] Initial dataset analysed (Kaggle) — found to be stethoscope-based
- [x] Main dataset selected: Coswara (phone / computer microphone)
- [x] Coswara EDA, preprocessing, participant-level split
- [x] Baseline: MFCC + classical ML (asthma / COVID-19 / any condition vs healthy, asthma vs COVID-19) + demographics-only and date-only baselines
- [ ] Pretrained audio embeddings / CNN on spectrograms
- [ ] Model evaluation
- [ ] Device implementation

## 👩‍💻 Author

**Karola Jędryczka**
AGH University of Krakow

[GitHub](https://github.com/k4rol4j)
