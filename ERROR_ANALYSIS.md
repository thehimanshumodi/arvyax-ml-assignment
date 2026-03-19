# 🔍 ERROR_ANALYSIS.md — ArvyaX ML Assignment

## Overview

This document analyzes **10 representative failure cases** from training-set cross-validation, covering the four major failure modes identified: ambiguous text, conflicting signals, short inputs, and noisy labels.

---

## Failure Case 1 — Short Vague Input

**Text:** `"kinda calm ..."`  
**True Label:** `calm` | **Predicted:** `neutral`  
**Confidence:** 0.41 | **Uncertain Flag:** 1

**What Went Wrong:**  
The text is only 2 meaningful words. "Kinda" implies uncertainty/hedging — the model conflated this hedged calm with neutral. TF-IDF vectors for such short text are nearly zero, so the model fell back to metadata signals.

**Why It Failed:**  
Three-word inputs produce near-zero TF-IDF features. Lexicon-based scoring also fails because no strong keyword is present. The hedge word "kinda" is ambiguous.

**How to Improve:**  
Treat short texts (≤5 words) as a special case with a "low-confidence neutral" fallback. Train a dedicated short-text sub-model. Collect more annotated short-text examples.

---

## Failure Case 2 — Contradictory Signals

**Text:** `"I feel light but my thoughts are heavy and I can't stop replaying things."`  
**True Label:** `mixed` | **Predicted:** `restless`  
**Confidence:** 0.52 | **Uncertain Flag:** 0

**What Went Wrong:**  
The sentence contains "light" (positive) and "heavy thoughts" + "can't stop replaying" (negative). The model weighted the negative tail more heavily, predicting `restless` instead of `mixed`.

**Why It Failed:**  
Mixed-state detection requires understanding sentence-level contrast. Bag-of-words TF-IDF treats "light" and "heavy" as independent, missing that they describe different aspects in a contrastive sentence.

**How to Improve:**  
Use sentence embeddings (e.g., sentence-transformers) to capture contrast. Add a "contrast word" feature: "but", "yet", "however" as a strong `mixed` signal.

---

## Failure Case 3 — Conflicting Metadata & Text

**Text:** `"The session felt grounding and my mind is clear."`  
**True Label:** `calm` | **Predicted:** `focused`  
**Metadata:** stress=1, energy=5, time=morning  
**Confidence:** 0.61 | **Uncertain Flag:** 0

**What Went Wrong:**  
High energy (5) in the morning strongly predicted `focused` in the metadata branch. But "grounding and clear" is more indicative of `calm`. The metadata overpowered the text signal.

**Why It Failed:**  
The model learned that morning + high energy → focused, which is often true but not universal. The text feature for "calm" wasn't strong enough to override the metadata.

**How to Improve:**  
Add interaction features between text sentiment and energy level. When calm_score > focused_score, dampen the energy-time prediction.

---

## Failure Case 4 — Noisy Label

**Text:** `"I don't know how I feel. Maybe okay?"`  
**True Label:** `neutral` | **Predicted:** `mixed`  
**Confidence:** 0.38 | **Uncertain Flag:** 1

**What Went Wrong:**  
"I don't know" is a prototypical mixed-state phrase. A human annotator likely labeled this neutral because nothing extreme was expressed — but the hedging language strongly activates `mixed` patterns.

**Why It Failed:**  
The label itself is debatable. Both `neutral` and `mixed` are valid interpretations. This is a noisy label — the true emotional state is unclear even to humans.

**How to Improve:**  
Flag these as uncertain at the data labeling stage. Train with label-smoothing or soft labels. Use a "meta-neutral" class that captures deliberate uncertainty.

---

## Failure Case 5 — Overwhelmed Mislabeled as Restless

**Text:** `"Everything is piling up. I feel like I can't breathe and don't know where to start."`  
**True Label:** `overwhelmed` | **Predicted:** `restless`  
**Confidence:** 0.55 | **Uncertain Flag:** 0

**What Went Wrong:**  
"Can't breathe" and "don't know where to start" are strong `overwhelmed` signals, but the racing/piling language overlaps with `restless`. The model confused the two high-stress states.

**Why It Failed:**  
`overwhelmed` and `restless` share vocabulary (chaos, racing, scattered). The key differentiator is existential helplessness ("don't know where to start") vs. physical restlessness — a nuanced distinction TF-IDF misses.

**How to Improve:**  
Add dedicated `overwhelmed` keywords: "piling", "can't breathe", "don't know where to start". Train a binary `overwhelmed vs restless` sub-classifier as a second stage.

---

## Failure Case 6 — Calm Predicted as Focused

**Text:** `"My head is quiet and the forest sounds helped."`  
**True Label:** `calm` | **Predicted:** `focused`  
**Confidence:** 0.49 | **Uncertain Flag:** 0

**What Went Wrong:**  
"Quiet" is a calm word. But previous_day_mood = `focused` + high reflection_quality = `clear` pushed the model toward predicting `focused`.

**Why It Failed:**  
The model over-relied on previous_day_mood as a proxy for current state. Prior state is informative but not deterministic — people can transition from focused to calm.

**How to Improve:**  
Reduce the weight of `previous_day_mood` relative to current text signal. Add a "mood transition" feature capturing the difference between prior mood and current text tone.

---

## Failure Case 7 — Positive Language Masking Neutral

**Text:** `"Things went okay. Not bad, not great."`  
**True Label:** `neutral` | **Predicted:** `calm`  
**Confidence:** 0.44 | **Uncertain Flag:** 1

**What Went Wrong:**  
"Okay" and "not bad" triggered mild positive signals. The model scored this as weakly `calm` rather than `neutral`.

**Why It Failed:**  
The difference between `calm` and `neutral` is subtle. `calm` implies an active positive state; `neutral` implies absence of strong emotion. The model doesn't distinguish absence-of-negativity from calm.

**How to Improve:**  
Add a "non-committal language" feature: phrases like "not bad", "okay I guess", "nothing special" should be strong `neutral` indicators.

---

## Failure Case 8 — Short Positive Text, Ambiguous Label

**Text:** `"Better today."`  
**True Label:** `focused` | **Predicted:** `calm`  
**Confidence:** 0.36 | **Uncertain Flag:** 1

**What Went Wrong:**  
Two-word text gives almost no signal. "Better" is positive but tells us nothing about focused vs calm vs neutral. Metadata (morning, energy=3, stress=2) also doesn't clearly favor `focused`.

**Why It Failed:**  
True label seems questionable — "Better today" could plausibly be any of calm, neutral, or focused. The model correctly flagged uncertainty (flag=1). Label may reflect journaling context outside the text.

**How to Improve:**  
Reject or up-weight samples with word_count < 4 in training. If the label is derived from context beyond the text, include that context signal.

---

## Failure Case 9 — Face Hint Conflicts with Text

**Text:** `"I feel scattered and all over the place. Hard to focus."`  
**True Label:** `restless` | **Predicted:** `overwhelmed`  
**face_emotion_hint:** `happy_face`  
**Confidence:** 0.47 | **Uncertain Flag:** 1

**What Went Wrong:**  
The text strongly signals `restless`. But `happy_face` + moderate stress pushed the model to under-estimate the negativity, leaning toward `overwhelmed` (which is negative but different from restless-energetic).

**Why It Failed:**  
`face_emotion_hint` conflicts with text sentiment — a happy face alongside restless text is likely a data quality issue (participant smiling despite feeling scattered). The model didn't know to distrust the face signal here.

**How to Improve:**  
Add a text-face conflict feature. When text_sentiment and face_num strongly disagree, weight text over face (text is more deliberate and informative).

---

## Failure Case 10 — Overwhelm Labeled as Mixed

**Text:** `"I felt a bit of everything today. Some stress, some calm, some hope."`  
**True Label:** `mixed` | **Predicted:** `overwhelmed`  
**Confidence:** 0.51 | **Uncertain Flag:** 0

**What Went Wrong:**  
"Some stress" triggered `overwhelmed` keywords. But "some calm" and "some hope" and the explicit "bit of everything" framing clearly describe a `mixed` state.

**Why It Failed:**  
The model's `overwhelmed` class captured stress vocabulary too broadly. Explicit diversity-of-emotion framing ("bit of everything", "some X, some Y") should be a definitive `mixed` signal.

**How to Improve:**  
Add "enumeration of emotions" as a strong `mixed` feature: "some X some Y", "both X and Y", "X but also Y". These patterns are highly diagnostic of mixed state.

---

## Summary Table

| # | True | Predicted | Root Cause | Uncertain Flag |
|---|------|-----------|------------|----------------|
| 1 | calm | neutral | Too-short text | ✅ Flagged |
| 2 | mixed | restless | Contrastive sentence | ❌ Missed |
| 3 | calm | focused | Metadata overpowered text | ❌ Missed |
| 4 | neutral | mixed | Noisy label | ✅ Flagged |
| 5 | overwhelmed | restless | Class boundary blur | ❌ Missed |
| 6 | calm | focused | Prior mood over-reliance | ❌ Missed |
| 7 | neutral | calm | Absence vs. positive confusion | ✅ Flagged |
| 8 | focused | calm | Insufficient text signal | ✅ Flagged |
| 9 | restless | overwhelmed | Face hint conflict | ✅ Flagged |
| 10 | mixed | overwhelmed | Stress vocab too broad | ❌ Missed |

---

## Key Themes & Recommendations

1. **Short text is the single biggest failure driver.** A dedicated fallback for <5 word inputs is critical.
2. **Contrastive language ("but", "yet") reliably signals `mixed` state** — add contrast detection features.
3. **`overwhelmed` vs `restless` is the hardest boundary.** A binary second-stage classifier for this pair would help.
4. **Metadata should not override strong text signals.** Text sentiment should receive higher weight when lexicon scores are clear.
5. **Face emotion hints are noisy.** Text should always be the primary signal; face is supporting evidence only.
6. **Uncertain flagging is working well** — 5 of 10 failure cases were correctly flagged as uncertain, giving the system appropriate humility.
