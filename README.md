# EEG Mental Arithmetic Classification

[中文说明](README.zh-CN.md)

Classifying **resting-state (0) vs. mental-arithmetic (1) EEG** from PhysioNet EEGMAT: 36 participants, 19 channels. **Python V2 is the recommended implementation**, with time-isolated evaluation, nested leave-one-subject-out (LOSO) validation, traditional classifiers and EEGNet. The original MATLAB coursework is preserved below as **historical V1**.

## Python V2 — results at a glance

The **Resume value** column uses the same rounding as the résumé; the next column preserves report precision and evaluation conditions. BA = balanced accuracy, averaged equally over 36 participants.

| Item | Resume value | Reported result / evaluation | Evidence |
|---|---|---|---|
| Dataset | **36 participants, 19 channels** | Rest (0) vs. mental arithmetic (1), PhysioNet EEGMAT | [Protocol](python-v2/README.md) |
| EEGNet cross-subject BA | **66.8%** | 66.84%; 128 Hz, nested LOSO, three fixed seeds | [Stage 3](docs/v2-stage3-report.md) |
| LDA within-subject BA | **91.4%** | 91.39%; 500 Hz, time-isolated blocks from the same recording | [Stage 2](docs/v2-stage2-report.md) |
| LDA cross-subject BA | **65.2%** | 65.23%; 500 Hz, nested LOSO | [Stage 2](docs/v2-stage2-report.md) |
| Model comparisons and ablations | **18 experiments** | 14 cross-subject + 4 time-isolated within-record experiments; not 18 ablations alone | [Experiment scope](docs/v2-stage2-report.md) |
| LR cross-subject BA, 2-second window | **63.1%** | 63.06%; 500 Hz, DE features | [Window ablation](docs/v2-stage2-report.md) |
| LR cross-subject BA, 4-second window | **66.5%** | 66.48%; 500 Hz, DE features | [Window ablation](docs/v2-stage2-report.md) |
| Window-ablation mean difference | **+3.4 percentage points** | +3.43 percentage points, computed from unrounded results; exploratory comparison | [Paired analysis](docs/v2-stage2-report.md) |

The 128 Hz LDA control has **64.77%** cross-subject BA; it is a different configuration from the 500 Hz **65.23%** result.

The 4-second window experiment increases the descriptive mean by **3.43 percentage points**. EEGNet results average the three seeds within each participant before averaging participants; they are not a best-seed result. Its paired BA comparison intervals against the 128 Hz traditional controls include zero, so no confirmed superiority is claimed.

Evidence: [traditional models and ablations](docs/v2-stage2-report.md) · [EEGNet and resampling comparisons](docs/v2-stage3-report.md) · [complete V2 report](docs/v2-final-report.md).

## Python V2 — method and reproduction

- Extract 57 differential-entropy features: 19 channels × θ/α/β bands; compare LR, shrinkage LDA and RBF SVM with a separate EEGNet time-series model.
- Split raw time intervals before windowing for within-record evaluation, with gaps between training, validation and test blocks.
- For cross-subject evaluation, hold out one participant and select settings only within the remaining participants; fit normalization only on training data.
- Retain configurations, input hashes, per-window predictions and model-replay checks. The final V2 report records **162 passing tests**.

Start with the [Python installation and reproduction guide](python-v2/README.md). Python V2 does not require MATLAB. Raw EDF data, trained weights and intermediate arrays are not distributed in the repository.

### Separate experiment: limited unlabeled calibration

On the **same held-out 24–60 second suffix**, with a 10-second unlabeled prefix per recording, BA is **62.58% without calibration**, **67.13% with diagonal standardization**, and **60.11% with reverse CORAL**. These use a different evaluation protocol from the main table and must not be combined into a single ranking. See [stage 4](docs/v2-stage4-report.md).

### Interpretation

This is task-condition classification, not a validated continuous cognitive-load measure. Each participant has one recording per condition, rest precedes arithmetic, and external or cross-session validation has not been completed. Window ablations and model comparisons remain exploratory. V2 controls the information flow introduced by this project; it cannot undo the data provider's preprocessing. DANN and additional ICA are not implemented.

## Historical MATLAB V1

The **52.68–56.24% LOSO accuracies** belong to the original MATLAB pipeline, not Python V2. Preprocessing, features, overlap and model selection differ between versions; the figures are not a controlled V1-to-V2 improvement estimate.

<details>
<summary>Expand historical MATLAB V1 results, code and running instructions</summary>

A MATLAB coursework project for classifying **resting-state vs. mental-arithmetic EEG** and comparing within-subject performance with generalization to unseen subjects.

The central observation is a large evaluation gap: saved within-subject test accuracies average **98.50–99.42%**, while leave-one-subject-out (LOSO) accuracies average **52.68–56.24%**. These results motivate further work on evaluation design and individual differences; they do not establish a reliable general-purpose cognitive-load detector.

## Pipeline

```text
Public EDF recordings (36 subjects, two conditions)
    → filtering, average reference, ICA + ICLabel
    → windowing (1 / 2 / 4 s; 0 / 50% overlap)
    → temporal and frequency-domain features
    → logistic regression / MLP / RBF SVM
    → within-subject testing and 36-fold LOSO
```

The implementation uses 19 EEG channels at 500 Hz and takes the first 60 seconds of each condition. Eight feature families are implemented: band-mean PSD, differential entropy (DE), log-energy, zero-crossing rate, kurtosis, skewness, mean and variance. The classification scripts select **2-second windows, 50% overlap and 76 DE features** (19 channels × four frequency bands), rather than combining all eight families.

## Saved results

Values below are arithmetic means over 36 subjects/folds, recomputed from the included CSV exports. F1 is computed for the mental-arithmetic positive class and then averaged across subjects; it is not a class-macro F1 score.

| Model | Within-subject test accuracy | Within-subject F1 | LOSO accuracy | LOSO F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 99.42% | 0.9945 | 54.78% | 0.4606 |
| MLP | 98.96% | 0.9900 | 56.24% | 0.4824 |
| RBF SVM | 98.50% | 0.9849 | 52.68% | 0.3750 |

- **Within-subject:** a separate model for each participant; each condition is split chronologically into 60% training, 20% validation and 20% testing windows.
- **LOSO:** train on 35 participants and test on the remaining participant, repeated 36 times.
- Normalization statistics are fitted on the training partition.
- Within-subject MLP/SVM settings are selected using validation data; LOSO uses fixed settings. These are different protocols, not a single-variable ablation.

The repository packages an existing experiment. MATLAB was **not rerun during publication**, and the original software versions and complete run logs are not available. Current code settings have not been independently matched against every historical MAT result.

## Selected exploratory figures

![Differential entropy distributions for the selected window configuration](figures/de-distribution.png)

![Alpha-band differential entropy by subject](figures/alpha-de-by-subject.png)

These plots are descriptive. Their significance annotations inherit the statistical limitations described below.

## Files

| File | Purpose |
|---|---|
| `a2_preprocessing_main.m` | EDF import, filtering, average reference, ICA and ICLabel review |
| `a1_visualization.m` | Optional visualization of preprocessed EEG |
| `b1_segmentation_feature_extraction.m` | Six window configurations and feature extraction |
| `b2_visualization_statistics.m` | Exploratory plots and statistical comparisons |
| `c1_subject_dependent_classification.m` | Within-subject model selection and evaluation |
| `c2_loso_classification.m` | Leave-one-subject-out evaluation |
| `results/` | Original CSV exports, including per-subject metrics |
| `docs/methodological-notes.md` | Evaluation caveats and possible follow-up work |

## Running the project

1. Install MATLAB with Signal Processing Toolbox and Statistics and Machine Learning Toolbox. The classification code uses `fitcnet`, `fitclinear` and `fitcsvm`; use a MATLAB release that provides these functions. Exact original versions were not recorded.
2. Add EEGLAB to the MATLAB path, with ICLabel, FIRfilt and the DIPFIT standard channel-location file available. The preprocessing script resolves `plugins/dipfit/standard_BESA/standard-10-5-cap385.elp` relative to EEGLAB; adjust that path if your installation uses a versioned plugin directory.
3. Download the [EEGMAT dataset, version 1.0.0](https://physionet.org/content/eegmat/1.0.0/). Place its EDF files in the following layout, or edit `data_dir` in the preprocessing script:

   ```text
   eeg-mental-arithmetic-classification/
     a2_preprocessing_main.m
     eeg-during-mental-arithmetic-tasks-1.0.0/
       eeg-during-mental-arithmetic-tasks-1.0.0/
         Subject00_1.edf
         Subject00_2.edf
         ...
   ```

4. Open this repository in MATLAB and run these scripts in order:

   ```matlab
   a2_preprocessing_main
   b1_segmentation_feature_extraction
   b2_visualization_statistics
   c1_subject_dependent_classification
   c2_loso_classification
   ```

Preprocessing opens an ICA review dialog for each recording. Existing preprocessed files are skipped, so remove or relocate stale outputs yourself before changing preprocessing settings. Running the classification scripts replaces the corresponding saved exports. The scripts create intermediate directories as needed; EDF/MAT files are excluded from version control.

The publication copy replaces machine-specific project paths with paths relative to each script. Signal processing and modeling logic otherwise remain unchanged.

## Interpretation and limitations

- Rest vs. arithmetic is a **task-condition contrast**, not a validated continuous or multi-level cognitive-load measure.
- Overlapping windows are created before chronological splitting, so neighboring windows across split boundaries share raw samples. Filtering and ICA also precede the within-subject split. The high within-subject figures should not be interpreted as independent-session or deployment performance.
- LOSO means are close to the balanced binary baseline. No claim of statistically significant superiority to chance is made.
- Exploratory Welch tests pool correlated channels/windows. Their p-values do not establish population-level effects; subject-level paired or repeated-measures analysis is needed.
- DE and the implemented log-energy feature are affine transforms of the same band-power quantity for a fixed window length, except for numerical clipping.
- The public recordings were already preprocessed by their providers. This pipeline applies additional cleaning; the dataset's stated acquisition filtering also needs clarification before interpreting gamma-band findings.
- Failed MLP/SVM fits can fall back to all-negative predictions. Original logs should be checked before attributing every low-performing fold to physiology.

See [methodological notes](docs/methodological-notes.md) for the historical V1 limitations and proposals. Implemented Python V2 work is documented separately above; the historical MATLAB pipeline is preserved.

</details>

## Data attribution and reuse

Data source: **EEG During Mental Arithmetic Tasks**, contributed by Igor Zyma, Sergii Tukaev and Ivan Seleznov, distributed via PhysioNet. Dataset DOI: [10.13026/C2JQ1P](https://doi.org/10.13026/C2JQ1P). The dataset page specifies the **Open Data Commons Attribution License v1.0**. Raw recordings are not redistributed here; obtain them from the source and follow its terms.

Please cite the original study when using this dataset:

> Zyma I, Tukaev S, Seleznov I, Kiyono K, Popov A, Chernykh M, Shpenkov O. Electroencephalograms during Mental Arithmetic Task Performance. *Data*. 2019;4(1):14. [doi:10.3390/data4010014](https://doi.org/10.3390/data4010014).

Also use the PhysioNet citation requested on the [dataset page](https://physionet.org/content/eegmat/1.0.0/): Pollard et al. (2026), *PhysioNet as a global platform for biomedical research*, Nature Health, [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z).

EEGLAB, ICLabel and MATLAB are external dependencies with their own licenses. No additional software license is granted by this repository at this time.
