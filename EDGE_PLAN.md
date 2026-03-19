# 📱 EDGE_PLAN.md — Mobile & On-Device Deployment

## ArvyaX Emotional Guidance System — Edge Deployment Plan

---

## Overview

The ArvyaX system must run on mobile devices (iOS/Android) with:
- No internet connection required
- Response latency < 200ms
- Battery/memory efficient
- Full privacy — no data leaves the device

---

## Current System Profile

| Component | Size | Latency |
|-----------|------|---------|
| GradientBoostingClassifier (state) | ~2 MB | ~15ms |
| GradientBoostingClassifier (intensity) | ~2 MB | ~15ms |
| TF-IDF Vectorizer (200 features) | ~0.5 MB | ~5ms |
| Lexicon dictionaries | ~10 KB | ~1ms |
| Decision engine (rules) | ~5 KB | <1ms |
| **Total** | **~4.5 MB** | **~37ms** |

✅ This is already edge-compatible. No model compression needed for Phase 1.

---

## Deployment Architecture

```
Mobile App (iOS / Android)
│
├── Input Layer
│   ├── Journal text input (text field)
│   ├── Slider inputs: sleep, energy, stress
│   ├── Dropdowns: time_of_day, ambience_type
│   └── Optional: camera → face_emotion_hint (on-device vision)
│
├── Inference Engine (bundled in app)
│   ├── TF-IDF Vectorizer (exported as JSON lookup table)
│   ├── GBM model (exported via ONNX or joblib)
│   ├── Lexicon keyword lists (plain JSON)
│   └── Decision engine (rule logic in Swift/Kotlin)
│
├── Output Layer
│   ├── Emotional state + intensity display
│   ├── What/when recommendation card
│   ├── Confidence bar visualization
│   └── Supportive message (template-based or tiny local LLM)
│
└── Local Storage (SQLite)
    ├── User history (last 30 days)
    ├── Personalization signals
    └── Offline feedback labels
```

---

## Export Strategy

### Step 1 — Export Models to ONNX
```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Export state model
onnx_model = convert_sklearn(state_model, 
    initial_types=[('input', FloatTensorType([None, n_features]))])
with open('state_model.onnx', 'wb') as f:
    f.write(onnx_model.SerializeToString())
# File size: ~1.5 MB after export
```

### Step 2 — Export TF-IDF Vocabulary
```python
import json
vocab = tfidf.vocabulary_
idf   = tfidf.idf_.tolist()
json.dump({'vocab': vocab, 'idf': idf}, open('tfidf.json', 'w'))
# File size: ~50 KB
```

### Step 3 — Bundle in Mobile App
- iOS: Use CoreML (convert ONNX → CoreML) + Swift inference
- Android: Use ONNX Runtime for Android (Java/Kotlin)
- React Native: Use ONNX Runtime Web (JavaScript)

---

## Latency Breakdown (On-Device Estimate)

| Step | iOS (A16 chip) | Android (mid-range) |
|------|---------------|---------------------|
| Text preprocessing | 5ms | 8ms |
| TF-IDF vectorization | 10ms | 15ms |
| GBM inference (state) | 20ms | 35ms |
| GBM inference (intensity) | 20ms | 35ms |
| Decision engine | <1ms | <1ms |
| UI render | 16ms | 16ms |
| **Total E2E** | **~72ms** | **~110ms** |

✅ Both well under 200ms target.

---

## Model Size Tradeoffs

| Option | Model | Size | Accuracy | Latency |
|--------|-------|------|----------|---------|
| **Phase 1 (Now)** | GradientBoosting + TF-IDF | 4.5 MB | Baseline | ~100ms |
| Phase 2 | Pruned GBM (max_depth=3, n_est=100) | 1.2 MB | -3% | ~40ms |
| Phase 3 | MobileDistilBERT embeddings | 22 MB | +8% | ~180ms |
| Phase 4 | Quantized TinyBERT | 15 MB | +6% | ~120ms |

**Recommendation:** Start with Phase 1 for immediate deployment. Move to Phase 3 when app grows and users have modern devices.

---

## Handling Missing Data On-Device

When users skip optional fields (face hint, sleep hours):
- Use median imputation (hardcoded from training data)
- sleep_hours default: 7.0
- energy_level default: 3
- stress_level default: 3
- face_emotion_hint default: "none" → score 0
- Increase uncertain_flag probability when >2 fields missing

---

## Privacy & Security

- ✅ All inference runs on-device — no data sent to server
- ✅ Journal text never leaves the phone
- ✅ User history stored in encrypted SQLite (SQLCipher)
- ✅ Model weights bundled in app binary — not downloadable separately
- ✅ GDPR compliant by design — no PII transmitted

---

## Personalization (Offline Learning)

After 2 weeks of usage, the app can fine-tune predictions locally:
1. Collect user feedback ("Did this recommendation help?")
2. Store (features, label, feedback) in local SQLite
3. Run lightweight online learning (sklearn partial_fit) weekly
4. Update model weights on-device only

This enables the system to adapt to individual users without any server-side data.

---

## Battery & Memory Optimization

| Strategy | Saving |
|----------|--------|
| Run inference only when journal is submitted (not on keystroke) | 95% CPU reduction |
| Cache TF-IDF vocabulary in memory after first load | 10ms saved per call |
| Use float16 model weights instead of float32 | 50% memory reduction |
| Background inference thread (non-blocking UI) | Smooth UX |

---

## Recommended Tech Stack

| Platform | Framework | Model Runtime |
|----------|-----------|---------------|
| iOS | Swift + SwiftUI | CoreML / ONNX Runtime |
| Android | Kotlin + Jetpack Compose | ONNX Runtime for Android |
| Cross-platform | React Native / Flutter | ONNX Runtime Web |
| Prototype | Streamlit (local) | scikit-learn directly |

---

## Phase Roadmap

```
Phase 1 (Now):     Streamlit local demo → validates UX
Phase 2 (Month 1): Android APK with ONNX Runtime
Phase 3 (Month 2): iOS App Store release with CoreML
Phase 4 (Month 3): Personalization + on-device fine-tuning
Phase 5 (Month 6): TinyBERT upgrade for better text understanding
```

---

## Key Insight

The current GradientBoosting + TF-IDF system is **already edge-ready** with no changes. The 4.5 MB bundle fits comfortably in any mobile app, runs in ~100ms, and requires no internet. This is a significant advantage over LLM-based approaches that require cloud inference and raise privacy concerns.

The system prioritizes **user trust** (private by default) and **reliability** (works offline) — both critical for a mental wellness application.
