"""Select and extract the Coswara recordings used in the thesis.

Coswara (Bhattacharya et al., Scientific Data 2023; https://github.com/iiscleap/Coswara-Data)
was crowdsourced in 2020-2022 through a web app: participants recorded themselves at
home with their own phone / computer microphone. Besides COVID-19 status, the metadata
contains self-reported pre-existing conditions, which is what this thesis uses.

Selection
---------
* disease groups:
    asthma     - `asthma == True`
    cld        - `cld == True`  (chronic lung disease, includes COPD)
    pneumonia  - `pneumonia == True`
    covid      - symptomatic COVID-19 (`positive_mild` / `positive_moderate`);
                 asymptomatic and "under validation" participants are not used
    multiple   - more than one of the above (flags are kept for every participant)
* healthy controls: `covid_status == "healthy"` and none of asthma / cld / pneumonia /
  other respiratory illness, frequency-matched to the disease participants on recording
  year, age band and sex (up to CONTROLS_PER_CASE controls per case, seed 42) - see `match_controls`
* sounds: breathing-deep, breathing-shallow, cough-heavy, cough-shallow

Each selected file is decoded, converted to mono, resampled to 16 kHz and saved as
lossless FLAC: data/raw/coswara/audio/<participant_id>/<sound>.flac
Metadata + manual quality labels (0 bad / 1 good / 2 excellent, from the dataset
authors) go to data/raw/coswara/coswara_selected.csv

Usage (needs a local clone of Coswara-Data, ~13 GB):
    git clone --depth 1 https://github.com/iiscleap/Coswara-Data
    python scripts/prepare_coswara.py --coswara-dir path/to/Coswara-Data
"""
from __future__ import annotations

import argparse
import glob
import io
import subprocess
import tarfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOUNDS = ["breathing-deep", "breathing-shallow", "cough-heavy", "cough-shallow"]
TARGET_SR = 16000
CONTROLS_PER_CASE = 2
AGE_BINS = [0, 30, 45, 60, 120]
SEED = 42
NOT_COVID = ["healthy", "no_resp_illness_exposed", "resp_illness_not_identified", "recovered_full"]
# symptomatic COVID-19 only: asymptomatic infections are not expected to change breathing / cough
COVID_POSITIVE = ["positive_mild", "positive_moderate"]


def is_true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "y", "yes"])


def match_controls(cases: pd.DataFrame, pool: pd.DataFrame, k: int) -> pd.DataFrame:
    """Frequency matching on recording year x age band x sex: up to k healthy controls
    per case in each stratum.

    Without it the groups differ strongly in age (healthy median ~30 y, chronic lung
    disease median ~60 y) and in recording period (most controls recorded in 2020, most
    CLD / pneumonia cases in 2021, while the recording app changed over time), so a
    classifier could learn age or recording period instead of disease.
    Some strata (e.g. 2021, age 60+) have fewer healthy volunteers than k x cases;
    then all available controls are taken and a residual imbalance remains.
    """
    def strata(df):
        year = df.record_date.astype(str).str[:4]
        return year + "_" + pd.cut(df.a, AGE_BINS).astype(str) + "_" + df.g.astype(str)

    cases_n = strata(cases).value_counts()
    pool = pool.assign(_s=strata(pool))
    picked = [grp.sample(n=min(len(grp), k * cases_n.get(s, 0)), random_state=SEED)
              for s, grp in pool.groupby("_s") if cases_n.get(s, 0) > 0]
    return pd.concat(picked).drop(columns="_s").copy()


def select_participants(coswara_dir: Path, controls_per_case: int = CONTROLS_PER_CASE) -> pd.DataFrame:
    meta = pd.read_csv(coswara_dir / "combined_data.csv")
    for c in ["asthma", "cld", "pneumonia", "others_resp"]:
        meta[c] = is_true(meta[c])

    meta["covid"] = meta.covid_status.isin(COVID_POSITIVE)
    lung = meta[["asthma", "cld", "pneumonia"]].any(axis=1)
    cases = meta[(lung & meta.covid_status.isin(NOT_COVID + COVID_POSITIVE)) | meta.covid].copy()
    healthy_pool = meta[(meta.covid_status == "healthy") & ~lung & ~meta.others_resp]
    healthy = match_controls(cases, healthy_pool, controls_per_case)

    n_cond = cases[["asthma", "cld", "pneumonia", "covid"]].sum(axis=1)
    cases["group"] = np.where(
        n_cond > 1, "multiple",
        np.select([cases.asthma, cases.cld, cases.pneumonia, cases.covid],
                  ["asthma", "cld", "pneumonia", "covid"], default=""))
    healthy["group"] = "healthy"
    sel = pd.concat([cases, healthy])

    # record_date folder of each participant (from the per-folder CSVs)
    folders = []
    for csv in glob.glob(str(coswara_dir / "2*" / "*.csv")):
        f = pd.read_csv(csv, usecols=["id"])
        f["folder"] = Path(csv).parent.name
        folders.append(f)
    sel = sel.merge(pd.concat(folders).drop_duplicates("id"), on="id", how="left")

    # manual quality labels from the dataset authors
    for snd in SOUNDS:
        q = pd.read_csv(coswara_dir / "annotations" / f"{snd}_labels.csv", skipinitialspace=True)
        q["id"] = q.FILENAME.str.replace(f"_{snd}", "", regex=False)
        sel = sel.merge(q[["id", "QUALITY"]].rename(columns={"QUALITY": f"quality_{snd}"}), on="id", how="left")
    return sel


def extract(sel: pd.DataFrame, coswara_dir: Path, out_dir: Path) -> pd.DataFrame:
    wanted = set(sel.id)
    info = {}
    for folder in sorted(sel.folder.dropna().unique()):
        parts = sorted(glob.glob(str(coswara_dir / folder / f"{folder}.tar.gz.*")))
        cat = subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=cat.stdout, mode="r|gz") as tar:
            for m in tar:
                p = Path(m.name)
                if not m.isfile() or p.suffix != ".wav" or p.stem not in SOUNDS or p.parent.name not in wanted:
                    continue
                pid, snd = p.parent.name, p.stem
                try:
                    y, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=True)
                except Exception as e:  # a few files in Coswara are empty / corrupted
                    info[(pid, snd)] = {"orig_sr": np.nan, "duration_s": 0.0, "error": type(e).__name__}
                    continue
                y = y.mean(axis=1)
                if len(y) == 0:
                    info[(pid, snd)] = {"orig_sr": sr, "duration_s": 0.0, "error": "empty"}
                    continue
                if sr != TARGET_SR:
                    y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR, res_type="soxr_hq")
                dst = out_dir / "audio" / pid / f"{snd}.flac"
                dst.parent.mkdir(parents=True, exist_ok=True)
                sf.write(dst, np.clip(y, -1, 1), TARGET_SR, subtype="PCM_16")
                info[(pid, snd)] = {"orig_sr": sr, "duration_s": len(y) / TARGET_SR, "error": ""}
        cat.wait()
        print(f"{folder}: done ({len(info)} files so far)")

    for snd in SOUNDS:
        sel[f"orig_sr_{snd}"] = [info.get((i, snd), {}).get("orig_sr", np.nan) for i in sel.id]
        sel[f"duration_{snd}"] = [info.get((i, snd), {}).get("duration_s", np.nan) for i in sel.id]
        sel[f"error_{snd}"] = [info.get((i, snd), {"error": "missing"})["error"] for i in sel.id]
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coswara-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/raw/coswara")
    ap.add_argument("--controls-per-case", type=int, default=CONTROLS_PER_CASE)
    a = ap.parse_args()

    sel = select_participants(a.coswara_dir, a.controls_per_case)
    print(sel.group.value_counts())
    sel = extract(sel, a.coswara_dir, a.out_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.out_dir / "coswara_selected.csv", index=False)
    print(f"saved metadata for {len(sel)} participants -> {a.out_dir / 'coswara_selected.csv'}")


if __name__ == "__main__":
    main()
