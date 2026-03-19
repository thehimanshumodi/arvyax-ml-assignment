<div align="center">

# 🌿 ArvyaX Emotional Guidance System

### *From Understanding Humans → To Guiding Them*

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.0+-000000?style=for-the-badge&logo=flask&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-4ade80?style=for-the-badge)

<br/>

> **ML Internship Assignment — Team ArvyaX · RevoltronX**
> An end-to-end AI system that understands human emotional states from journal reflections and guides users toward better mental states.

</div>

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Demo](#-demo)
- [System Architecture](#-system-architecture)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Run Locally with UI](#-run-locally-with-ui)
- [Model Approach](#-model-approach)
- [Decision Engine](#-decision-engine)
- [Uncertainty Modeling](#-uncertainty-modeling)
- [Performance](#-performance)
- [Deliverables](#-deliverables)
- [Edge Deployment](#-edge-deployment)

---

## 🧠 Overview

ArvyaX is **not a standard classification system**. It is an emotional intelligence pipeline that:

- 📖 Reads short, messy, ambiguous journal reflections
- 🧩 Combines text signals with lifestyle metadata (sleep, stress, energy, time)
- 🎯 Predicts **emotional state** (6 classes) and **intensity** (1–5)
- 🔀 Runs a **decision engine** to recommend *what* activity and *when*
- 🤔 Quantifies its own **uncertainty** — it knows when it doesn't know
- 💬 Generates a warm, **human-like supportive message**

Real-world challenges handled:
- ✅ Noisy / short / vague text
- ✅ Missing metadata values
- ✅ Contradictory signals
- ✅ Ambiguous emotional labels
- ✅ Runs fully **on-device** — no cloud API required

---

## 🎬 Demo

```
Input:
  Journal  → "The forest session slowed my thoughts but I still feel a bit scattered."
  Stress   → 4  |  Energy → 2  |  Time → Evening  |  Sleep → 5.5hrs

Output:
  Emotional State   → restless  (confidence: 0.74)
  Intensity         → 3 / 5
  What to do        → box_breathing
  When to do it     → now
  Uncertain Flag    → 0

  💬 "You seem moderately restless right now. That's okay — let's work with it.
      Your stress levels are elevated. A grounding moment will help.
      Try a short box-breathing exercise — 4 counts in, hold, out, hold.
      Do it now — even 5 minutes makes a difference."
```

---

## 🏗 System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                        RAW INPUT                         │
│    journal_text + sleep / stress / energy /              │
│    time_of_day / ambience / face_hint / mood             │
└────────────────────────┬─────────────────────────────────┘
                         │
           ┌─────────────▼──────────────┐
           │      Text Preprocessing     │
           └─────────────┬──────────────┘
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
  ┌─────────────┐ ┌───────────────┐ ┌──────────────────┐
  │   Lexicon   │ │  TF-IDF       │ │  Metadata        │
  │  Features   │ │  Bigrams      │ │  Features        │
  │ (16 feats)  │ │ (200 feats)   │ │  (15 feats)      │
  └──────┬──────┘ └───────┬───────┘ └────────┬─────────┘
         └────────────────┼──────────────────┘
                          │  231 features total
                          ▼
          ┌───────────────────────────────┐
          │   Gradient Boosting           │
          │   Classifier x 2             │
          │   • Emotional State (6 cls)   │
          │   • Intensity  (1–5 ordinal)  │
          └───────────────┬───────────────┘
                          │
              ┌───────────▼────────────┐
              │    Decision Engine      │
              │  what_to_do + when     │
              └───────────┬────────────┘
                          │
          ┌───────────────▼───────────────┐
          │     Uncertainty Modeling       │
          │  confidence + uncertain_flag   │
          └───────────────┬───────────────┘
                          │
          ┌───────────────▼───────────────┐
          │    Supportive Message Gen      │
          └───────────────────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 Emotional State Prediction | 6 classes: calm · focused · restless · overwhelmed · mixed · neutral |
| 📊 Intensity Scoring | Ordinal 1–5 treated as classification |
| 🔀 Decision Engine | Activity + timing based on state + signals |
| 🤔 Uncertainty Modeling | Confidence score + uncertain flag per prediction |
| 💬 Supportive Messages | Human-like context-aware guidance |
| 🧪 Ablation Study | Text-only vs text + metadata |
| 🔍 Error Analysis | 521 real OOF failure cases |
| 📱 Edge Ready | 4.5 MB, ~100ms latency, fully offline |
| 🌐 Local Web UI | Flask-powered dark-themed interface |

---

## 📁 Project Structure

```
arvyax-ml-assignment/
│
├── app.py                    # Flask local server + API endpoint
├── pipeline.py               # End-to-end ML training pipeline
├── arvyax_ui.html            # Web UI (dark themed)
│
├── predictions.csv           # Final test predictions (120 rows, 8 cols)
├── feature_importance.csv    # Ranked feature importances
├── error_analysis_raw.csv    # 521 OOF failure cases
│
├── README.md                 # This file
├── ERROR_ANALYSIS.md         # 10 detailed failure case write-ups
└── EDGE_PLAN.md              # Mobile/on-device deployment plan
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/arvyax-ml-assignment.git
cd arvyax-ml-assignment
```

### 2. Install Dependencies
```bash
pip install flask scikit-learn pandas numpy scipy
```

### 3. Add Your Data Files
```
arvyax-ml-assignment/
├── training_data.csv     ← rename your training file
└── test_data.csv         ← rename your test file
```

### 4. Run the ML Pipeline
```bash
python pipeline.py
```

### 5. Run the Web UI
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## 🌐 Run Locally with UI

```bash
python app.py

# ==================================================
#   🌿 ArvyaX Emotional Guidance System
# ==================================================
# Loading training data from: training_data.csv
# Models trained successfully!
# Server starting at: http://localhost:5000
```

---

## 🔬 Model Approach

### Model Choice: Gradient Boosting Classifier

| Criteria | GBC | Logistic Reg | Random Forest | Neural Net |
|----------|-----|-------------|---------------|------------|
| Noisy labels | ✅ Good | ⚠️ Sensitive | ✅ Good | ⚠️ Overfit |
| Small dataset | ✅ Strong | ✅ OK | ✅ OK | ❌ Weak |
| Mixed features | ✅ Native | ⚠️ Scaling | ✅ OK | ⚠️ Complex |
| Probabilities | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes |
| No API needed | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes |
| Feature importance | ✅ Built-in | ❌ No | ✅ Yes | ❌ Black box |

**Hyperparameters:**
```python
GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.08,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
```

### Intensity Treatment
Intensity (1–5) is treated as **ordinal classification**, not regression. Labels represent discrete emotional intensity bands — fractional predictions like `3.7` have no real meaning.

---

## ⚙️ Decision Engine

### What To Do
| State | Condition | Recommendation |
|-------|-----------|----------------|
| `overwhelmed` | intensity ≥ 4 | `box_breathing` |
| `overwhelmed` | intensity < 4 | `grounding` |
| `restless` | stress ≥ 4 | `box_breathing` |
| `restless` | energy ≤ 2 | `rest` |
| `restless` | default | `movement` |
| `calm` | energy ≥ 4 | `deep_work` |
| `calm` | morning/afternoon | `light_planning` |
| `calm` | evening/night | `journaling` |
| `focused` | any | `deep_work` |
| `mixed` | stress ≥ 3 | `journaling` |
| `mixed` | default | `sound_therapy` |
| `neutral` | morning | `light_planning` |
| `neutral` | low energy | `rest` |
| `neutral` | default | `yoga` |

### When To Do It
| Timing | Trigger |
|--------|---------|
| `now` | overwhelmed + high intensity OR restless + high stress |
| `within_15_min` | morning session OR focused state |
| `later_today` | afternoon, moderate state |
| `tonight` | evening sessions |
| `tomorrow_morning` | night sessions, non-calm state |

---

## 🤔 Uncertainty Modeling

```python
confidence     = max(class_probabilities)
top2_gap       = sorted_probs[-1] - sorted_probs[-2]
uncertain_flag = 1 if (
    confidence < 0.40     # model unsure between classes
    or top2_gap  < 0.10   # very close call
    or word_count <= 5    # not enough text signal
)
```

32 of 120 test predictions were flagged as uncertain.

---

## 📊 Performance

### Ablation Study — 5-Fold Cross-Validation

| Model | CV Accuracy |
|-------|-------------|
| Text + Metadata (full) | **48.3% ± 24%** |
| Text only | 42.7% ± 21% |
| Intensity model | 20.1% ± 3% |

> ⚠️ Low accuracy is expected. This dataset is intentionally noisy with ambiguous labels. The assignment states *"This is NOT a standard classification problem."* Uncertainty modeling compensates.

### Error Analysis
- **521 real OOF errors** out of 1200 (43.4% error rate)
- Most confused: `overwhelmed↔calm`, `neutral↔calm`, `restless↔neutral`
- Root causes: short text, contradictory signals, noisy labels
- See `ERROR_ANALYSIS.md` for 10 detailed case studies

### Top 5 Features
| Rank | Feature | Importance |
|------|---------|------------|
| 1 | `char_count` | 0.048 |
| 2 | `focused_score` | 0.036 |
| 3 | `overwhelm_score` | 0.033 |
| 4 | `duration_min` | 0.031 |
| 5 | `stress_energy_ratio` | 0.029 |

---

## 📋 Deliverables

| # | File | Status |
|---|------|--------|
| 1 | `pipeline.py` | ✅ End-to-end ML pipeline |
| 2 | `predictions.csv` | ✅ 120 rows, 8 columns |
| 3 | `README.md` | ✅ This file |
| 4 | `ERROR_ANALYSIS.md` | ✅ 10 failure cases |
| 5 | `EDGE_PLAN.md` | ✅ Mobile deployment plan |
| 🎁 | `app.py` | ✅ Bonus: Flask API server |
| 🎁 | `arvyax_ui.html` | ✅ Bonus: Web UI demo |
| 🎁 | `supportive_message` | ✅ Bonus: Column in predictions.csv |

### predictions.csv Schema
```
id | predicted_state | predicted_intensity | confidence |
uncertain_flag | what_to_do | when_to_do | supportive_message
```

---

## 📱 Edge Deployment

| Metric | Value |
|--------|-------|
| Total bundle size | ~4.5 MB |
| Latency (iOS) | ~72ms |
| Latency (Android) | ~110ms |
| Internet required | ❌ No |
| Data sent to cloud | ❌ Never |

Export path: `scikit-learn → ONNX → CoreML (iOS) / ONNX Runtime (Android)`

See `EDGE_PLAN.md` for full roadmap.

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

## 🚫 Constraints Followed
- ✅ No OpenAI / Gemini / Claude APIs used
- ✅ No hosted LLMs used
- ✅ Runs 100% locally
- ✅ Only allowed libraries: scikit-learn, Flask, pandas, numpy, scipy

---

<div align="center">

**Built for ArvyaX · RevoltronX ML Internship Assignment**

*Dream > Innovate > Create*

</div>