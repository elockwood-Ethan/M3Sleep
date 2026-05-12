# M3Sleep

M3Sleep is a research-first sleep staging project for the following fixed problem:

- dataset: `SleepEDF-78`
- teacher inputs: `Fpz-Cz EEG`, `Pz-Oz EEG`, `horizontal EOG`
- student input: `Fpz-Cz EEG only`
- task: 5-class sleep staging (`W/N1/N2/N3/REM`)
- protocol: subject-wise 5-fold cross-validation

This repository is intentionally conservative. The first runnable version keeps only the parts needed to test the core hypothesis:

> A multimodal teacher explicitly regularized for cross-modal alignment and missing-modality robustness transfers more useful knowledge to a single-channel EEG student than a naive multimodal teacher.

## What is implemented

- manifest-based dataset loading for real Sleep-EDF preprocessing outputs
- mock dataset mode so the project runs before data are downloaded
- modality-specific teacher encoders
- lightweight EEG-anchor alignment loss
- masked multimodal fusion
- unimodal auxiliary heads
- single-channel 1D-ResNet student
- logit-level and feature-level distillation
- standard sleep staging metrics

## What is intentionally not in the main branch

- diffusion / flow matching
- latent completion
- temporal smoothing as a main module
- temporal consistency as a main module
- ECG-only student

These can be explored later, but they are not needed to validate the first paper claim.

## Project structure

```text
M3Sleep/
  configs/
    config.yaml
    data/sleepedf78.yaml
    model/teacher_student.yaml
    train/default.yaml
  scripts/
    preprocess_sleepedf.py
    smoke_test.py
  src/
    data/
      preprocessing.py
      sleepedf_dataset.py
    eval/
      metrics.py
    losses/
      alignment.py
      distillation.py
    models/
      encoders.py
      fusion.py
      student.py
      teacher.py
    utils/
      io.py
      seed.py
    train.py
  requirements.txt
```

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the smoke test

This does not require Sleep-EDF to be downloaded.

```bash
python scripts/smoke_test.py
```

### 3. Run mock training

```bash
python -m src.train --config configs/config.yaml
```

## Recommended dataset strategy

### Best first dataset for this idea

Start with **SleepEDF-78**.

Reason:

- it matches the paper claim directly: two EEG channels + EOG for a multimodal teacher, one EEG channel for the student
- it is public and widely benchmarked
- protocol choices are easier to control than on SHHS

### Better second dataset after the core idea is validated

After the first result is stable, add one external dataset:

- `ISRUC-Sleep` if you want easier open access and heterogeneous patients
- `SHHS` if you want scale and stronger external validation

Do not start from SHHS. It is larger, messier, and makes debugging harder.

## How to process Sleep-EDF after download

Use `scripts/preprocess_sleepedf.py` after downloading the EDF files.

The preprocessing policy implemented in this repository follows the common benchmark setup:

- keep `EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal`
- resample to `100 Hz`
- segment into `30 s` epochs
- merge `Sleep stage 3` and `Sleep stage 4` into `N3`
- remove `Movement time` and `Sleep stage ?`
- keep at most `30 min` wake before sleep onset and after final awakening
- store one processed tensor file per PSG record
- build a CSV manifest with `subject_id`, `record_id`, and file path

Important:

- never split by epoch
- keep all nights from the same subject in the same fold
- do not treat `SleepEDF-20` as an external validation dataset; it is derived from the same corpus

## Suggested GitHub -> AutoDL workflow

1. Build and test the project locally in this directory.
2. Push the repository to GitHub or Gitee.
3. Clone it on AutoDL.
4. Install dependencies on AutoDL.
5. Run `scripts/smoke_test.py`.
6. Run mock training once.
7. Download and preprocess Sleep-EDF.
8. Switch `use_mock: false` in `configs/data/sleepedf78.yaml`.

## Minimal next experiment

Before adding any new modules, run these four baselines:

1. student only
2. teacher upper bound
3. naive KD without robust-teacher components
4. full M3Sleep

If the full model is not better than baseline 3, the current claim is not supported.
