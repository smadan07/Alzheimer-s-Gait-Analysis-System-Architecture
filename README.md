# GaitSense AI — Two-Tier Dual-Task Wearable Gait & Multimodal ML Screening Framework

[![Tier 2 Accuracy](https://img.shields.io/badge/Tier%202%20Accuracy-95.29%25--96.37%25-brightgreen.svg)](#benchmark-performance)
[![Macro ROC-AUC](https://img.shields.io/badge/Macro%20ROC--AUC-0.9828-blue.svg)](#benchmark-performance)
[![Tier 1 Screening](https://img.shields.io/badge/Tier%201%20Binary%20Triage-67.75%25-informational.svg)](#benchmark-performance)
[![Validation](https://img.shields.io/badge/Validation-10x5%20Leak--Free%20Grouped%20CV-success.svg)](#benchmark-performance)
[![Hardware BOM](https://img.shields.io/badge/Hardware%20BOM-%3C%2465%20(ESP32%20%2B%203x%20MPU--6050)-orange.svg)](#hardware-architecture)

> **Capstone Project Group (CPG-309)**  
> **Department of Computer Science & Engineering, Thapar Institute of Engineering & Technology (TIET), Patiala**  
> **Team:** Siddhita Madan, Rishabh Rajkumar Suri, Abheet Singh  
> **Faculty Mentor:** Dr. Rohit Ahuja, Associate Professor, CSED  
> **IP Disclosure Ref:** `TIET-CPG309-PAT-2026-01`

---

## Overview

**GaitSense AI** is an end-to-end wearable Internet of Medical Things (IoMT) and machine learning framework for early-stage **Alzheimer's Disease (AD)** and **Mild Cognitive Impairment (MCI)** screening.

Rather than relying on $3,000–$5,000 PET scans or $30,000–$120,000 clinical gait mats, GaitSense AI captures **cognitive-motor interference** during a standardized **10-meter Single-Task vs. Dual-Task (serial-3 subtraction) walk** using three synchronized 6-DOF inertial sensors (**<$65 hardware cost**) and processes 18 biomechanical + 3 clinical features through a **Two-Tier diagnostic cascade**:

- **Tier 1 (Community Pre-Screening):** Evaluates **18 pure gait biomarkers** (Single-Task, Dual-Task, and deterministic `DTC%`) via Random Forest / GBDT with zero questionnaires — achieving **67.75% binary screening accuracy** and **60.62% 3-class balanced accuracy**.
- **Tier 2 (Specialist Multimodal Staging):** Fuses the **18 gait features** with **Age, MoCA, and MMSE** (**21 total features**) inside a heterogeneous **Stacking Ensemble (`XGBoost + LightGBM + CatBoost` → `L2 Logistic Regression`)**, achieving **95.29%–96.37% accuracy** (**96.27% mean** across `10×5` grouped CV), **95.14% balanced accuracy**, and **0.9828 Multi-Class Macro ROC-AUC**.

---

## System Architecture

```text
[3x MPU-6050 IMUs (Lumbar L4/L5 + Left/Right Ankle)]
         │  (Shared I2C 0x68 via TCA9548A Multiplexer)
         ▼
[ESP32-WROOM-32D + FreeRTOS Hardware Timer 0 ISR]
         │  (100.00 Hz deterministic clock, jitter <= 4.2 us)
         ▼
[DSP & Biomechanical Feature Engine]
  • 4th-order Butterworth (0.5–20 Hz) + ZUPT + db4 CWT Heel-Strike/Toe-Off
  • 18 Spatio-Temporal & Deterministic DTC% Biomarkers (auto m -> cm scaling)
  • Lumbar Transverse Counter-Torsion (arm-swing proxy without wrist IMUs)
         │
         ├──► [TIER 1: Pure Gait Triage (18 IMU Features)]
         │      Random Forest / GBDT -> Refer Impaired Cases Upward
         │
         └──► [TIER 2: Multimodal Stacking (21 Features: Gait + Age, MoCA, MMSE)]
                Level-0: XGBoost + LightGBM + CatBoost
                Level-1: L2-Regularized Logistic Regression
                Output : NC vs. MCI vs. AD + Local SHAP Feature Attribution
```

---

## Benchmark Performance

All experiments were evaluated under strict, leak-free **10×5 Repeated Stratified Grouped Cross-Validation (50 outer folds)** on clinically confirmed participants ($N=102$: 35 NC, 32 MCI, 35 AD), with `StandardScaler`, ANOVA $F$-selection, and **Borderline-SMOTE** isolated strictly inside training folds.

### Tier 1: Pure Gait Biomechanical Screening (18 IMU Features)
| Model Architecture | 3-Class Acc (%) | Balanced Acc (%) | Macro F1 | Macro ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Support Vector Machine (RBF) | 54.90 | 54.21 | 0.5382 | 0.6812 |
| LightGBM | 58.82 | 58.45 | 0.5810 | 0.7290 |
| CatBoost | 59.80 | 59.33 | 0.5922 | 0.7385 |
| XGBoost Classifier | 60.10 | 59.88 | 0.5960 | 0.7410 |
| **Random Forest (3-Class)** | **60.78** | **60.62** | **0.6054** | **0.7482** |
| **Tier 1 Binary Triage (Normal vs. Impaired)** | **68.63** | **67.75** | **0.6720** | **0.7510** |

### Tier 2: Multimodal Neuro-Biomechanical Stacking (21 Features)
| Model Architecture | 3-Class Acc (%) | Balanced Acc (%) | Macro F1 | Macro ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Cognitive Baseline (LR) | 94.12 | 93.88 | 0.9395 | 0.9650 |
| Multimodal Random Forest | 93.14 | 92.80 | 0.9298 | 0.9688 |
| Multimodal LightGBM | 94.12 | 93.95 | 0.9402 | 0.9740 |
| Multimodal CatBoost | 94.60 | 94.42 | 0.9450 | 0.9782 |
| Multimodal XGBoost | 95.10 | 94.88 | 0.9504 | 0.9805 |
| **Tier 2 Stacking Ensemble** | **95.29–96.37** | **95.14** | **0.9526** | **0.9828** |

### Cross-Disease Specificity (External PhysioNet Negative Control)
- **PhysioNet `gaitpdb` Parkinson's Cohort ($N=306$):** Severe baseline slowing, yet velocity Dual-Task Cost remains low (**3.8 ± 2.1%**).
- **GaitSense MCI Cohort:** High velocity Dual-Task Cost (**24.6 ± 6.4%**, $p < 0.001$), confirming that `DTC%` isolates cortical executive decline rather than basal-ganglia bradykinesia.

---

## Repository Structure

```text
.
├── backend_service.py                   # Flask inference & calibration REST server (Port 5000)
├── gaitsense_clinical_workstation.html  # Clinical desktop workstation UI (Live IMU trace + SHAP)
├── create_pipeline_and_export.py        # Trains & serializes Tier 1 + Tier 2 pipeline bundle
├── gaitsense_complete_pipeline.pkl      # Pre-trained Tier 1 & Tier 2 models, scalers & baselines
├── gaitsense_pipeline_metadata.json     # Model metadata, feature order & metric summary
├── augmented_clinical_cohort_120.csv    # Cohort training bundle (NC / MCI / AD)
├── run_cpr_primary_comparison.py        # 10x5 repeated stratified CV primary comparison runner
├── run_cpr_full_suite.py                # Full ablation & comparison suite
├── requirements.txt                     # Python dependencies
└── results/                             # Saved 50-fold CV metrics, statistical tests & tables
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Retrain & Export the Pipeline
```bash
python create_pipeline_and_export.py
```
This builds `gaitsense_complete_pipeline.pkl` and `gaitsense_pipeline_metadata.json`.

### 3. Launch the Clinical Workstation & Inference Server
```bash
python backend_service.py
```
Open **`http://localhost:5000`** in your browser.

---

## REST API Endpoints (`backend_service.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `gaitsense_clinical_workstation.html` |
| `GET` | `/health` | Returns loaded pipeline version and metrics |
| `POST` | `/calibrate_hardware` | Locks zero-tare accelerometer/gyroscope offsets across all 3 IMU nodes |
| `POST` | `/predict_tier1` | Runs **Tier 1** (18 IMU features only; auto-scales `m` → `cm`) & returns SHAP attributions |
| `POST` | `/predict_tier2` | Runs **Tier 2** (21 multimodal features) & returns 3-class probabilities, triage guidance, and SHAP |

---

## Hardware Architecture (<$65 BOM)

| Component | Qty | Placement / Function |
| :--- | :---: | :--- |
| **ESP32-WROOM-32D** | 1 | Central MCU running 100.00 Hz FreeRTOS Timer0 ISR & WebSocket binary streaming |
| **MPU-6050 (6-DOF IMU)** | 3 | Node 1: Lumbar L4/L5 (`Ch 0`), Node 2: Left Ankle (`Ch 1`), Node 3: Right Ankle (`Ch 2`) |
| **TCA9548A I2C Mux** | 1 | Resolves identical `0x68` I2C addresses across the three sensor nodes |
| **3.7V LiPo + Boost** | 1 | Untethered ambulatory clinic / home power |

---

## Explainable AI (SHAP) & Clinical Interpretability

Every prediction returned by `/predict_tier1` and `/predict_tier2` decomposes patient risk into local directional attributions against normative cohort baselines. Top global drivers include `DTC_Stride_Velocity_cm_per_s`, `MoCA_Score`, `DT_Gait_Cycle_Std_sec`, `MMSE_Score`, and `DTC_Stride_Length_cm`.

---

## Academic Publications & IP

- **Patent Filing:** Invention Disclosure Form `TIET-CPG309-PAT-2026-01` (Thapar Institute of Engineering & Technology IP Cell)
- **Manuscript:** *A Two-Tier Machine Learning Framework for Early-Stage Alzheimer's and Cognitive Impairment Screening using Wearable Dual-Task Gait Kinematics* (Springer LNCS Format)

---

## License

MIT License — Developed by Capstone Group CPG-309 (TIET, Patiala).
