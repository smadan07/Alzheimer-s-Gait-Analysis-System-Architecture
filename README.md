# 🧠 GaitSense AI: Wearable IoMT Telemetry & Multi-Modal Stacking Ensemble for Alzheimer's & MCI Triaging

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Node.js: 18+](https://img.shields.io/badge/Node.js-18%2B-green.svg)](https://nodejs.org/)
[![Hardware: ESP32 + MPU6050](https://img.shields.io/badge/Hardware-ESP32%20%7C%20MPU6050-red.svg)](https://www.espressif.com/)
[![Accuracy: 95.05%](https://img.shields.io/badge/Multi--Modal%20Accuracy-95.05%25-brightgreen.svg)](#-model-benchmarks)
[![Multi-Class AUC: 98.28%](https://img.shields.io/badge/Multi--Class%20ROC--AUC-98.28%25-blueviolet.svg)](#-model-benchmarks)

> **Capstone Project Group (CPG No. 309)**  
> **Institution:** Department of Computer Science & Engineering, Thapar Institute of Engineering & Technology (TIET), Patiala  
> **Primary Author & Lead Developer:** Siddhita Madan (102483082)  
> **Faculty Mentor:** Dr. Rohit Ahuja, Assistant Professor, CSED  

---

## 📌 Executive Overview

Early diagnosis of Alzheimer's Disease (AD) and Mild Cognitive Impairment (MCI) is traditionally hindered by high clinical costs ($>\$2,500$ for PET/MRI or invasive lumbar punctures) and late-stage symptom onset. 

**GaitSense AI** is a decentralized, end-to-end **Internet-of-Medical-Things (IoMT) Cyber-Physical System** that non-invasively screens and stratifies cognitive-motor degradation in real time. By capturing sub-conscious motor-cognitive interference during **Dual-Task Walking** (counting backward while walking) using an ultra-low-cost ($< ₹5,750 / \$65$) 3-node wearable IMU harness, the system achieves **95.05% Accuracy and 98.28% Multi-Class ROC-AUC** across Normal Cognition, MCI, and Alzheimer's Disease.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    END-TO-END SYSTEM PIPELINE                                   │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │
   ┌─────────────────────────────────────────────┼─────────────────────────────────────────────┐
   ▼                                             ▼                                             ▼
[1. Wearable Sensor Node]             [2. Telemetry Gateway]              [3. ML Microservice & UI]
 • 3x MPU6050 6-DOF IMUs               • Node.js WebSocket Bridge          • 3-Stage Stacking Ensemble
 • TCA9548A I2C Multiplexer            • 4th-Order Butterworth DSP         • Multi-Modal Cognitive Fusion
 • ESP32 DevKit V1 @ 100 Hz            • 18-Feature DTC Extractor          • Live Clinical Web Dashboard
```

---

## 🏗️ System Architecture

The project is structured into three decoupled, production-grade microservices:

```
Capstone/
├── ml_microservice/           # Python Flask ML & Deep Learning Microservice (Port 8000)
│   ├── artifacts/             # Exported production models (.pkl, .pt, and metadata.json)
│   │   ├── multimodal_model.pkl    # 95.05% Acc / 98.28% AUC Multi-Modal Stacking Model
│   │   ├── ensemble_model.pkl      # 73.83% Acc / 88.40% AUC Pure Kinematic Stacking
│   │   ├── dl_model.pt             # PyTorch GaitTabularResNet (73.46% Acc)
│   │   └── cnn1d_model.pt          # PyTorch GaitCNN1D (66.04% Acc)
│   ├── app.py                 # REST API with dynamic inference engine router
│   ├── train_multimodal.py    # Multi-modal training pipeline (5-fold stratified CV)
│   └── run_team_ensemble.py   # 3-Stage Stacking screening, tuning & training pipeline
│
├── telemetry_backend/         # Node.js WebSocket & DSP Bridge (Port 5000)
│   ├── pipeline/
│   │   └── dsp_placeholders.js# Heel-strike peak detection & DTC computation
│   ├── server.js              # 100 Hz continuous sensor stream ingester (<15ms latency)
│   └── package.json
│
├── clinical_dashboard/        # React 18 / Vite Frontend Application
│   └── (Interactive real-time clinical dashboard UI)
│
├── dashboard.html             # Standalone, zero-dependency browser clinical interface
│
├── Data_Sheet_1_...xlsx       # Clinical cohort dataset (102 subjects, 73 multi-modal dimensions)
└── gait_final_dll.csv         # Scaled kinematic dataset (7,068 stride-windowed cycles, 18 features)
```

---

## 🔬 Core Algorithmic & Scientific Innovations

### 1. Dual-Deployment Diagnostic Paradigm
Our system solves the clinical trade-off between **autonomous screening** and **comprehensive hospital consultation**:

| Deployment Tier | Input Modality | Model Architecture | Evaluated Dataset | Benchmark Score |
| :--- | :--- | :--- | :---: | :---: |
| **Tier 1: Clinical Consultation Mode** | **Wearable Gait + Age + MoCA + MMSE + Education** | Multi-Modal Stacking Ensemble | 102 Clinical Subjects | **95.05% Accuracy<br>98.28% Multi-Class AUC** |
| **Tier 2: Autonomous Wearable Screening** | **Pure 18-Feature DTC Kinematics (Zero Surveys)** | 3-Stage Kinematic Stacking Ensemble | 7,068 Stride Cycles (1,414 unseen test) | **73.83% Test Accuracy<br>88.40% Multi-Class AUC<br>91.77% Screening AUC** |

---

### 2. Multi-Paradigm Stacking Ensemble Architecture
Unlike existing literature that relies on isolated single classifiers, our inference engine features a **3-Stage Heterogeneous Stacking Architecture**:

```
[Level-0 Heterogeneous Base Pool]
  ├── Random Forest (150 trees, max_depth=6) ───> Bagging Variance Reduction
  ├── Extra Trees (150 trees, max_depth=6) ─────> Extreme Randomization & Outlier Resistance
  ├── XGBoost (150 trees, max_depth=4) ─────────> Sequential Bias Reduction (MCI Boundary)
  ├── HistGradientBoosting (150 iters) ────────> Discretized 256-Bin Regularization
  └── Support Vector Classifier (RBF Kernel) ───> Non-Linear Maximum-Margin Hyperplane
                     │
                     ▼ (Internal 3-Fold Out-of-Fold Probability Matrix: Z in R^{N x 15})
[Level-1 Meta-Learner Aggregator]
  └── Logistic Regression Meta-Learner (C=1.0, L2 Penalty)
                     │ (Dynamically learns optimal trust weights across base models)
                     ▼
[Final 3-Class Triaging: Normal Cognition (NC) | Early MCI | Alzheimer's Disease (AD)]
```

---

### 3. Cognitive Reserve Normalization (Zero Demographic Bias)
To prevent decision trees from naively predicting dementia based on chronological age, we model Age and Education as **interaction normalizing covariates** based on Stern's Cognitive Reserve Hypothesis (*The Lancet Neurology, 2012*):

$$\text{DTC}_{\text{norm}} = \text{DTC}_k \times \left(1.0 + \frac{16 - \text{Years of Education}}{16.0}\right) \times \left(\frac{60.0}{\text{Age}}\right)$$

---

## 📊 Model Benchmarks & Validation Metrics

### Multi-Modal Clinical Consultation Model (5-Fold Stratified CV with Fold-Isolated SMOTE)
* **Accuracy:** **95.05%** ($\pm 2.45\%$)
* **Multi-Class ROC-AUC (One-vs-Rest):** **98.28%**
* **Macro Sensitivity (Recall):** **95.48%** (Zero-miss clinical safety)
* **Macro F1-Score:** **95.20%**
* **Macro Precision:** **95.12%**

### Pure Sensor Kinematic Model (7,068 Stride Dataset on 1,414 Unseen Test Samples)
* **Test Accuracy:** **73.83%**
* **Multi-Class ROC-AUC:** **88.40%**
* **Diagnostic Screening ROC-AUC (AD vs. NC):** **91.77%**
* **Macro F1-Score:** **73.16%**

---

## ⚡ Quick Start & Execution Guide

### Prerequisites
* Python 3.10+
* Node.js 18+
* Modern Web Browser (Chrome, Edge, Firefox)

### 1. Launch the Machine Learning Microservice (Flask)
```bash
cd ml_microservice
pip install -r requirements.txt
python app.py
# Runs on http://127.0.0.1:8000
```

### 2. Launch the Real-Time Telemetry Gateway (Node.js)
```bash
cd telemetry_backend
npm install
npm start
# Runs on http://127.0.0.1:5000 (WebSocket on ws://localhost:5000)
```

### 3. Open the Interactive Clinical Dashboard
You can run the standalone dashboard instantly via Python's built-in HTTP server:
```bash
# In the project root directory:
python -m http.server 5173
```
Open **`http://localhost:5173/dashboard.html`** in your browser.

---

## 🔌 Hardware Setup (Bill of Materials < ₹5,750 / $65)

| Component | Quantity | Role | Placement |
| :--- | :---: | :--- | :--- |
| **ESP32 DevKit V1** | 1 | Microcontroller (100 Hz fixed-rate I2C acquisition) | Waist Mount |
| **MPU6050 6-DOF IMUs** | 3 | Synchronized linear acceleration & gyroscope | Left Foot, Right Foot, Lumbar (L3–L5) |
| **TCA9548A Multiplexer** | 1 | Resolves `0x68` I2C hardware bus address conflict | Waist Hub |
| **LiPo Battery Pack (3.7V)**| 1 | Portable ambulatory power supply | Waist Mount |

---

## 📜 Intellectual Property & Patent Status

This project comprises **five formal patent claims** covering:
1. Decentralized 3-node wearable IMU telemetry topology with I2C address conflict resolution.
2. Insole-free gyroscopic zero-crossing stride segmentation and 18-feature DTC extraction engine.
3. Multi-modal cognitive reserve interaction normalization method.
4. Heterogeneous stacking ensemble with out-of-fold probability meta-learning.
5. Asynchronous real-time IoMT edge-to-cloud microservice pipeline.

---

## 👩‍💻 Authors & Academic Credits

* **Primary Project Lead & Developer:** Siddhita Madan (Roll No. 102483082)
* **Team Members:** Rishabh Suri (102495019), Rhythm (102303530), Manan Garg (102303777), Nishtha Mehta (102319050)
* **Academic Mentor:** Dr. Rohit Ahuja, Assistant Professor, CSED, Thapar Institute of Engineering and Technology (TIET), Patiala

---

## 📄 License
This repository is licensed under the [MIT License](LICENSE).
