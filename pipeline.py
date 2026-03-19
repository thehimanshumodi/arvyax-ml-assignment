"""
ArvyaX ML Assignment — Full Pipeline
Team: ArvyaX · RevoltronX
Author: Candidate Submission
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from scipy.sparse import hstack, csr_matrix
import re
import json

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("ArvyaX ML Pipeline Starting...")
print("=" * 60)

train = pd.read_csv('src/Sample_arvyax_reflective_dataset.csv')
test  = pd.read_csv('src/arvyax_test_inputs.csv')

print(f"Train: {train.shape} | Test: {test.shape}")

# ─────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# Emotional keyword lexicon
CALM_WORDS      = ['calm', 'peace', 'settle', 'relax', 'still', 'quiet', 'breathe', 'slow', 'gentle', 'ease', 'serene', 'rest']
RESTLESS_WORDS  = ['racing', 'buzz', 'drift', 'distract', 'scatter', 'restless', 'uneasy', 'anxious', 'fidget', 'wander', 'spin']
FOCUSED_WORDS   = ['focus', 'clear', 'sharp', 'organize', 'plan', 'direct', 'center', 'think', 'concentrate', 'productive', 'goal']
OVERWHELM_WORDS = ['overwhelm', 'too much', 'chaotic', 'flood', 'pressure', 'heavy', 'burden', 'drown', 'stuck', 'exhaust', 'crash']
MIXED_WORDS     = ['mixed', 'contradict', 'both', 'sometimes', 'though', 'yet', 'but', 'however', 'idk', 'unclear', 'unsure']
NEUTRAL_WORDS   = ['okay', 'fine', 'alright', 'ok', 'usual', 'normal', 'standard', 'neutral', 'average', 'moderate']
POSITIVE_WORDS  = ['good', 'great', 'better', 'happy', 'wonderful', 'amazing', 'joy', 'love', 'excited', 'hopeful', 'bright']
NEGATIVE_WORDS  = ['bad', 'worse', 'sad', 'unhappy', 'terrible', 'awful', 'dread', 'fear', 'hopeless', 'lost', 'fail']

def extract_text_features(text):
    t = clean_text(text)
    words = t.split()
    n = max(len(words), 1)
    feats = {}
    feats['word_count']      = len(words)
    feats['char_count']      = len(t)
    feats['avg_word_len']    = np.mean([len(w) for w in words]) if words else 0
    feats['calm_score']      = sum(w in t for w in CALM_WORDS) / n
    feats['restless_score']  = sum(w in t for w in RESTLESS_WORDS) / n
    feats['focused_score']   = sum(w in t for w in FOCUSED_WORDS) / n
    feats['overwhelm_score'] = sum(w in t for w in OVERWHELM_WORDS) / n
    feats['mixed_score']     = sum(w in t for w in MIXED_WORDS) / n
    feats['neutral_score']   = sum(w in t for w in NEUTRAL_WORDS) / n
    feats['positive_score']  = sum(w in t for w in POSITIVE_WORDS) / n
    feats['negative_score']  = sum(w in t for w in NEGATIVE_WORDS) / n
    feats['is_short']        = int(len(words) <= 5)
    feats['has_negation']    = int(any(w in t for w in ['not', "n't", 'never', 'no', 'hardly']))
    feats['exclamation']     = text.count('!') if isinstance(text, str) else 0
    feats['question']        = text.count('?') if isinstance(text, str) else 0
    # Sentiment polarity
    feats['sentiment_polarity'] = feats['positive_score'] - feats['negative_score']
    return feats

# ─────────────────────────────────────────────
# 3. METADATA FEATURE ENGINEERING
# ─────────────────────────────────────────────
TIME_MAP      = {'morning': 0, 'afternoon': 1, 'evening': 2, 'night': 3}
MOOD_MAP      = {'calm': 0, 'focused': 1, 'mixed': 2, 'overwhelmed': 3, 'restless': 4, 'neutral': 5}
FACE_MAP      = {'happy_face': 2, 'calm_face': 1, 'neutral_face': 0, 'tired_face': -1, 'sad_face': -2, 'angry_face': -3, 'none': 0}
QUALITY_MAP   = {'clear': 1, 'vague': 0}
AMBIENCE_MAP  = {'forest': 0, 'ocean': 1, 'rain': 2, 'mountain': 3, 'cafe': 4}

def build_meta_features(df):
    df = df.copy()
    df['sleep_hours']       = pd.to_numeric(df['sleep_hours'], errors='coerce')
    df['energy_level']      = pd.to_numeric(df['energy_level'], errors='coerce')
    df['stress_level']      = pd.to_numeric(df['stress_level'], errors='coerce')
    df['duration_min']      = pd.to_numeric(df['duration_min'], errors='coerce')

    df['time_num']          = df['time_of_day'].map(TIME_MAP).fillna(1)
    df['prev_mood_num']     = df['previous_day_mood'].map(MOOD_MAP).fillna(2)
    df['face_num']          = df['face_emotion_hint'].map(FACE_MAP).fillna(0)
    df['quality_num']       = df['reflection_quality'].map(QUALITY_MAP).fillna(0)
    df['ambience_num']      = df['ambience_type'].map(AMBIENCE_MAP).fillna(0)

    # Impute numeric
    df['sleep_hours']       = df['sleep_hours'].fillna(df['sleep_hours'].median())
    df['energy_level']      = df['energy_level'].fillna(df['energy_level'].median())
    df['stress_level']      = df['stress_level'].fillna(df['stress_level'].median())
    df['duration_min']      = df['duration_min'].fillna(df['duration_min'].median())

    # Derived features
    df['stress_energy_ratio'] = df['stress_level'] / (df['energy_level'] + 1)
    df['sleep_deficit']       = np.maximum(0, 7 - df['sleep_hours'])
    df['is_night_session']    = (df['time_of_day'] == 'night').astype(int)
    df['short_session']       = (df['duration_min'] <= 5).astype(int)
    df['high_stress']         = (df['stress_level'] >= 4).astype(int)
    df['low_energy']          = (df['energy_level'] <= 2).astype(int)

    meta_cols = [
        'sleep_hours', 'energy_level', 'stress_level', 'duration_min',
        'time_num', 'prev_mood_num', 'face_num', 'quality_num', 'ambience_num',
        'stress_energy_ratio', 'sleep_deficit', 'is_night_session',
        'short_session', 'high_stress', 'low_energy'
    ]
    return df[meta_cols]

# ─────────────────────────────────────────────
# 4. FEATURE ASSEMBLY
# ─────────────────────────────────────────────
def build_features(df, tfidf=None, fit=False):
    # Text-lexicon features
    lex_feats = pd.DataFrame([extract_text_features(t) for t in df['journal_text']])
    # Meta features
    meta_feats = build_meta_features(df)
    # TF-IDF
    clean_texts = df['journal_text'].apply(clean_text)
    if fit:
        tfidf = TfidfVectorizer(max_features=200, ngram_range=(1,2), sublinear_tf=True)
        tfidf_mat = tfidf.fit_transform(clean_texts)
    else:
        tfidf_mat = tfidf.transform(clean_texts)
    # Combine dense features
    dense = np.hstack([lex_feats.values, meta_feats.values])
    # Scale
    return dense, tfidf_mat, tfidf

print("\n[1/6] Building features...")
X_dense_train, X_tfidf_train, tfidf = build_features(train, fit=True)
X_dense_test,  X_tfidf_test,  _     = build_features(test,  tfidf=tfidf, fit=False)

scaler = StandardScaler()
X_dense_train_s = scaler.fit_transform(X_dense_train)
X_dense_test_s  = scaler.transform(X_dense_test)

X_full_train = hstack([csr_matrix(X_dense_train_s), X_tfidf_train])
X_full_test  = hstack([csr_matrix(X_dense_test_s),  X_tfidf_test])

# Text only (for ablation)
X_text_train = X_tfidf_train
X_text_test  = X_tfidf_test

# ─────────────────────────────────────────────
# 5. ENCODE TARGETS
# ─────────────────────────────────────────────
le_state = LabelEncoder()
y_state = le_state.fit_transform(train['emotional_state'])
y_intensity = train['intensity'].values

print(f"Classes: {le_state.classes_}")

# ─────────────────────────────────────────────
# 6. PART 1 — EMOTIONAL STATE PREDICTION
# ─────────────────────────────────────────────
print("\n[2/6] Training Emotional State model...")

state_model = GradientBoostingClassifier(
    n_estimators=300, learning_rate=0.08, max_depth=4,
    subsample=0.8, random_state=42
)
# Use dense+tfidf — convert to dense for GB
X_full_train_dense = np.hstack([X_dense_train_s, X_tfidf_train.toarray()])
X_full_test_dense  = np.hstack([X_dense_test_s,  X_tfidf_test.toarray()])

state_model.fit(X_full_train_dense, y_state)

cv_state = cross_val_score(state_model, X_full_train_dense, y_state, cv=5, scoring='accuracy')
print(f"  State CV Accuracy: {cv_state.mean():.3f} ± {cv_state.std():.3f}")

# Ablation: text only
state_text_only = GradientBoostingClassifier(n_estimators=200, random_state=42)
state_text_only.fit(X_tfidf_train.toarray(), y_state)
cv_text = cross_val_score(state_text_only, X_tfidf_train.toarray(), y_state, cv=5, scoring='accuracy')
print(f"  Text-only CV Accuracy: {cv_text.mean():.3f} ± {cv_text.std():.3f}")

# ─────────────────────────────────────────────
# 7. PART 2 — INTENSITY PREDICTION
# ─────────────────────────────────────────────
print("\n[3/6] Training Intensity model (classification)...")

# Treating as classification (ordinal 1-5)
intensity_model = GradientBoostingClassifier(
    n_estimators=300, learning_rate=0.08, max_depth=4,
    subsample=0.8, random_state=42
)
intensity_model.fit(X_full_train_dense, y_intensity)
cv_int = cross_val_score(intensity_model, X_full_train_dense, y_intensity, cv=5, scoring='accuracy')
print(f"  Intensity CV Accuracy: {cv_int.mean():.3f} ± {cv_int.std():.3f}")

# ─────────────────────────────────────────────
# 8. PART 3 — DECISION ENGINE
# ─────────────────────────────────────────────
def decision_engine(predicted_state, intensity, stress, energy, time_of_day):
    """
    Rule-based + signal-weighted decision engine.
    Returns what_to_do, when_to_do.
    """
    state = predicted_state.lower()
    t     = str(time_of_day).lower()
    stress  = float(stress) if not np.isnan(float(stress)) else 3.0
    energy  = float(energy) if not np.isnan(float(energy)) else 3.0
    intensity = int(intensity)

    # ── WHAT TO DO ──
    if state == 'overwhelmed':
        if intensity >= 4:
            what = 'box_breathing'
        else:
            what = 'grounding'
    elif state == 'restless':
        if stress >= 4:
            what = 'box_breathing'
        elif energy <= 2:
            what = 'rest'
        else:
            what = 'movement'
    elif state == 'calm':
        if energy >= 4:
            what = 'deep_work'
        elif t in ['morning', 'afternoon']:
            what = 'light_planning'
        else:
            what = 'journaling'
    elif state == 'focused':
        what = 'deep_work'
    elif state == 'mixed':
        if stress >= 3:
            what = 'journaling'
        else:
            what = 'sound_therapy'
    else:  # neutral
        if t == 'morning':
            what = 'light_planning'
        elif energy <= 2:
            what = 'rest'
        else:
            what = 'yoga'

    # ── WHEN TO DO IT ──
    if t == 'night':
        if state in ['calm', 'neutral']:
            when = 'tonight'
        else:
            when = 'tomorrow_morning'
    elif state == 'overwhelmed' and intensity >= 4:
        when = 'now'
    elif state == 'restless' and stress >= 4:
        when = 'now'
    elif state in ['focused', 'calm'] and energy >= 3:
        when = 'now'
    elif t == 'morning':
        when = 'within_15_min'
    elif t == 'afternoon':
        when = 'later_today'
    elif t == 'evening':
        when = 'tonight'
    else:
        when = 'within_15_min'

    return what, when

# ─────────────────────────────────────────────
# 9. PART 4 — UNCERTAINTY MODELING
# ─────────────────────────────────────────────
def compute_uncertainty(proba_array, text):
    """
    Confidence = max class probability.
    Uncertain if: max_prob < 0.45, or text is short/vague.
    """
    max_prob = proba_array.max()
    top2_diff = np.sort(proba_array)[-1] - np.sort(proba_array)[-2]
    is_short = len(str(text).split()) <= 5
    # Uncertain if low confidence or very short/vague text
    uncertain = int(max_prob < 0.40 or top2_diff < 0.10 or is_short)
    return round(float(max_prob), 3), uncertain

# ─────────────────────────────────────────────
# 10. GENERATE PREDICTIONS
# ─────────────────────────────────────────────
print("\n[4/6] Generating predictions on test set...")

state_probas    = state_model.predict_proba(X_full_test_dense)
state_preds_enc = state_model.predict(X_full_test_dense)
state_preds     = le_state.inverse_transform(state_preds_enc)
intensity_preds = intensity_model.predict(X_full_test_dense)

rows = []
for i, row in test.iterrows():
    idx = i - test.index[0]
    s = state_preds[idx]
    inten = intensity_preds[idx]
    proba = state_probas[idx]
    conf, unc = compute_uncertainty(proba, row['journal_text'])

    stress  = row['stress_level'] if not pd.isna(row['stress_level']) else 3
    energy  = row['energy_level'] if not pd.isna(row['energy_level']) else 3
    tod     = row['time_of_day']

    what, when = decision_engine(s, inten, stress, energy, tod)

    rows.append({
        'id':                  row['id'],
        'predicted_state':     s,
        'predicted_intensity': int(inten),
        'confidence':          conf,
        'uncertain_flag':      unc,
        'what_to_do':          what,
        'when_to_do':          when
    })

predictions = pd.DataFrame(rows)
predictions.to_csv('predictions.csv', index=False)
print(f"  Saved predictions.csv — {len(predictions)} rows")
print(predictions.head(10).to_string())

# ─────────────────────────────────────────────
# 11. FEATURE IMPORTANCE (Part 5)
# ─────────────────────────────────────────────
print("\n[5/6] Feature importance analysis...")
lex_feat_names = list(pd.DataFrame([extract_text_features("x")]).columns)
meta_feat_names = [
    'sleep_hours', 'energy_level', 'stress_level', 'duration_min',
    'time_num', 'prev_mood_num', 'face_num', 'quality_num', 'ambience_num',
    'stress_energy_ratio', 'sleep_deficit', 'is_night_session',
    'short_session', 'high_stress', 'low_energy'
]
tfidf_feat_names = [f'tfidf_{w}' for w in tfidf.get_feature_names_out()]
all_feat_names = lex_feat_names + meta_feat_names + tfidf_feat_names

importances = state_model.feature_importances_
feat_imp = pd.DataFrame({'feature': all_feat_names, 'importance': importances})
feat_imp = feat_imp.sort_values('importance', ascending=False)

print("\nTop 20 features:")
print(feat_imp.head(20).to_string(index=False))

feat_imp.to_csv('feature_importance.csv', index=False)

# ─────────────────────────────────────────────
# 12. ERROR ANALYSIS (Part 7)
# ─────────────────────────────────────────────
print("\n[6/6] Error analysis on training data...")

train_state_probas = state_model.predict_proba(X_full_train_dense)
train_preds_enc    = state_model.predict(X_full_train_dense)
train_preds        = le_state.inverse_transform(train_preds_enc)
train_true         = le_state.inverse_transform(y_state)

error_rows = []
for i in range(len(train)):
    if train_preds[i] != train_true[i]:
        proba = train_state_probas[i]
        conf  = proba.max()
        text  = train.iloc[i]['journal_text']
        error_rows.append({
            'id':        train.iloc[i]['id'],
            'text':      text,
            'true':      train_true[i],
            'predicted': train_preds[i],
            'confidence':round(conf, 3),
            'word_count':len(str(text).split()),
            'stress':    train.iloc[i]['stress_level'],
            'energy':    train.iloc[i]['energy_level'],
        })

error_df = pd.DataFrame(error_rows)
if not error_df.empty and 'confidence' in error_df.columns:
    error_df = error_df.sort_values('confidence', ascending=False)
print(f"  Total errors: {len(error_df)} / {len(train)}")
print(f"  Error rate: {len(error_df)/len(train):.2%}")
error_df.to_csv('error_analysis_raw.csv', index=False)
print("Done! All outputs saved.")

# Summary stats
print("\n── Prediction Summary ──")
print(predictions['predicted_state'].value_counts())
print("\nUncertain predictions:", predictions['uncertain_flag'].sum())
print("What to do distribution:")
print(predictions['what_to_do'].value_counts())
print("\nWhen to do distribution:")
print(predictions['when_to_do'].value_counts())
