"""
ArvyaX — Local Flask Server
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import warnings, re, os
warnings.filterwarnings('ignore')

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__, static_folder='.')

# ─────────────────────────────────────────────
# GLOBALS — model trained once on startup
# ─────────────────────────────────────────────
state_model      = None
intensity_model  = None
le_state         = None
tfidf            = None
scaler           = None

# ─────────────────────────────────────────────
# TEXT CLEANING & FEATURE EXTRACTION
# ─────────────────────────────────────────────
CALM_WORDS      = ['calm','peace','settle','relax','still','quiet','breathe','slow','gentle','ease','serene','rest']
RESTLESS_WORDS  = ['racing','buzz','drift','distract','scatter','restless','uneasy','anxious','fidget','wander','spin']
FOCUSED_WORDS   = ['focus','clear','sharp','organize','plan','direct','center','think','concentrate','productive','goal']
OVERWHELM_WORDS = ['overwhelm','too much','chaotic','flood','pressure','heavy','burden','drown','stuck','exhaust','crash']
MIXED_WORDS     = ['mixed','contradict','both','sometimes','though','yet','but','however','idk','unclear','unsure']
NEUTRAL_WORDS   = ['okay','fine','alright','ok','usual','normal','standard','neutral','average','moderate']
POSITIVE_WORDS  = ['good','great','better','happy','wonderful','amazing','joy','love','excited','hopeful','bright']
NEGATIVE_WORDS  = ['bad','worse','sad','unhappy','terrible','awful','dread','fear','hopeless','lost','fail']

def clean_text(text):
    if pd.isna(text): return ""
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def extract_text_features(text):
    t = clean_text(text)
    words = t.split()
    n = max(len(words), 1)
    feats = {}
    feats['word_count']         = len(words)
    feats['char_count']         = len(t)
    feats['avg_word_len']       = np.mean([len(w) for w in words]) if words else 0
    feats['calm_score']         = sum(w in t for w in CALM_WORDS) / n
    feats['restless_score']     = sum(w in t for w in RESTLESS_WORDS) / n
    feats['focused_score']      = sum(w in t for w in FOCUSED_WORDS) / n
    feats['overwhelm_score']    = sum(w in t for w in OVERWHELM_WORDS) / n
    feats['mixed_score']        = sum(w in t for w in MIXED_WORDS) / n
    feats['neutral_score']      = sum(w in t for w in NEUTRAL_WORDS) / n
    feats['positive_score']     = sum(w in t for w in POSITIVE_WORDS) / n
    feats['negative_score']     = sum(w in t for w in NEGATIVE_WORDS) / n
    feats['is_short']           = int(len(words) <= 5)
    feats['has_negation']       = int(any(w in t for w in ['not',"n't",'never','no','hardly']))
    feats['exclamation']        = str(text).count('!')
    feats['question']           = str(text).count('?')
    feats['sentiment_polarity'] = feats['positive_score'] - feats['negative_score']
    return feats

TIME_MAP    = {'morning':0,'afternoon':1,'evening':2,'night':3}
MOOD_MAP    = {'calm':0,'focused':1,'mixed':2,'overwhelmed':3,'restless':4,'neutral':5}
FACE_MAP    = {'happy_face':2,'calm_face':1,'neutral_face':0,'tired_face':-1,'sad_face':-2,'angry_face':-3,'none':0}
QUALITY_MAP = {'clear':1,'vague':0}
AMBIENCE_MAP= {'forest':0,'ocean':1,'rain':2,'mountain':3,'cafe':4}

def build_meta_features(df):
    df = df.copy()
    for col in ['sleep_hours','energy_level','stress_level','duration_min']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['time_num']          = df['time_of_day'].map(TIME_MAP).fillna(1)
    df['prev_mood_num']     = df['previous_day_mood'].map(MOOD_MAP).fillna(2)
    df['face_num']          = df['face_emotion_hint'].map(FACE_MAP).fillna(0)
    df['quality_num']       = df['reflection_quality'].map(QUALITY_MAP).fillna(0)
    df['ambience_num']      = df['ambience_type'].map(AMBIENCE_MAP).fillna(0)
    df['sleep_hours']       = df['sleep_hours'].fillna(7)
    df['energy_level']      = df['energy_level'].fillna(3)
    df['stress_level']      = df['stress_level'].fillna(3)
    df['duration_min']      = df['duration_min'].fillna(15)
    df['stress_energy_ratio']= df['stress_level'] / (df['energy_level'] + 1)
    df['sleep_deficit']     = np.maximum(0, 7 - df['sleep_hours'])
    df['is_night_session']  = (df['time_of_day'] == 'night').astype(int)
    df['short_session']     = (df['duration_min'] <= 5).astype(int)
    df['high_stress']       = (df['stress_level'] >= 4).astype(int)
    df['low_energy']        = (df['energy_level'] <= 2).astype(int)
    meta_cols = [
        'sleep_hours','energy_level','stress_level','duration_min',
        'time_num','prev_mood_num','face_num','quality_num','ambience_num',
        'stress_energy_ratio','sleep_deficit','is_night_session',
        'short_session','high_stress','low_energy'
    ]
    return df[meta_cols]

def build_features(df, fit=False):
    global tfidf, scaler
    lex   = pd.DataFrame([extract_text_features(t) for t in df['journal_text']])
    meta  = build_meta_features(df)
    texts = df['journal_text'].apply(clean_text)
    if fit:
        tfidf  = TfidfVectorizer(max_features=200, ngram_range=(1,2), sublinear_tf=True)
        scaler = StandardScaler()
        tfidf_mat  = tfidf.fit_transform(texts)
        dense      = np.hstack([lex.values, meta.values])
        dense_s    = scaler.fit_transform(dense)
    else:
        tfidf_mat  = tfidf.transform(texts)
        dense      = np.hstack([lex.values, meta.values])
        dense_s    = scaler.transform(dense)
    return np.hstack([dense_s, tfidf_mat.toarray()])

# ─────────────────────────────────────────────
# DECISION ENGINE
# ─────────────────────────────────────────────
def decision_engine(state, intensity, stress, energy, tod):
    state = state.lower(); tod = str(tod).lower()
    stress = float(stress); energy = float(energy); intensity = int(intensity)
    if state == 'overwhelmed':
        what = 'box_breathing' if intensity >= 4 else 'grounding'
    elif state == 'restless':
        what = 'box_breathing' if stress >= 4 else ('rest' if energy <= 2 else 'movement')
    elif state == 'calm':
        what = 'deep_work' if energy >= 4 else ('light_planning' if tod in ['morning','afternoon'] else 'journaling')
    elif state == 'focused':
        what = 'deep_work'
    elif state == 'mixed':
        what = 'journaling' if stress >= 3 else 'sound_therapy'
    else:
        what = 'light_planning' if tod == 'morning' else ('rest' if energy <= 2 else 'yoga')

    if tod == 'night':
        when = 'tonight' if state in ['calm','neutral'] else 'tomorrow_morning'
    elif state == 'overwhelmed' and intensity >= 4:
        when = 'now'
    elif state == 'restless' and stress >= 4:
        when = 'now'
    elif state in ['focused','calm'] and energy >= 3:
        when = 'now'
    elif tod == 'morning':
        when = 'within_15_min'
    elif tod == 'afternoon':
        when = 'later_today'
    else:
        when = 'tonight'
    return what, when

# ─────────────────────────────────────────────
# SUPPORTIVE MESSAGE
# ─────────────────────────────────────────────
def generate_message(state, intensity, what, when, stress, energy, tod):
    adv = ['slightly','somewhat','moderately','quite','very'][min(int(intensity)-1, 4)]
    openers = {
        'calm':        f"You seem {adv} calm right now — that's a good place to be.",
        'focused':     f"You're feeling {adv} focused, which is great energy to work with.",
        'restless':    f"You seem {adv} restless right now. That's okay — let's work with it.",
        'overwhelmed': f"It sounds like things feel {adv} overwhelming. You're not alone in that.",
        'mixed':       f"Your energy feels {adv} mixed right now — a little bit of everything.",
        'neutral':     f"You're in a fairly neutral space, which is a calm starting point.",
    }
    opener = openers.get(state, f"You're feeling {adv} {state} right now.")
    if stress >= 4 and energy <= 2:
        bridge = "Your stress is high and energy is low — let's be gentle with yourself."
    elif stress >= 4:
        bridge = "Your stress levels are elevated. A grounding moment will help."
    elif energy <= 2:
        bridge = "Your energy is low right now — no need to push through."
    elif energy >= 4 and state == 'focused':
        bridge = "You have great energy to channel into something meaningful."
    elif tod == 'night':
        bridge = "Since it's late, let's wind things down gradually."
    elif tod == 'morning':
        bridge = "Starting your morning with intention sets a great tone for the day."
    else:
        bridge = "A small intentional step now can shift your whole momentum."
    actions = {
        'box_breathing':  "Try a short box-breathing exercise — 4 counts in, hold, out, hold.",
        'grounding':      "A quick grounding exercise will anchor you back to the present.",
        'journaling':     "Spend a few minutes journaling — let the thoughts flow without judgment.",
        'deep_work':      "This is a good window for deep, focused work. Dive in.",
        'light_planning': "A gentle planning session — just sketch your top 2–3 intentions.",
        'rest':           "Give yourself permission to rest. Restoration is productive too.",
        'movement':       "Some light movement — a short walk or stretch — will shift your energy.",
        'sound_therapy':  "Try a sound therapy or ambient session to re-center your mind.",
        'yoga':           "A short yoga session will help release built-up tension.",
        'pause':          "Simply pause. Take three slow, deep breaths before anything else.",
    }
    action = actions.get(what, f"Try {what.replace('_',' ')} for a few minutes.")
    timings = {
        'now':              "Do it now — even 5 minutes makes a difference.",
        'within_15_min':    "Try to start within the next 15 minutes.",
        'later_today':      "Set aside time for this later today.",
        'tonight':          "Save this for tonight as part of your wind-down.",
        'tomorrow_morning': "Make this your first intentional act tomorrow morning.",
    }
    timing = timings.get(when, "Find a moment for this soon.")
    return f"{opener} {bridge} {action} {timing}"

# ─────────────────────────────────────────────
# TRAIN MODEL ON STARTUP
# ─────────────────────────────────────────────
def train_model():
    global state_model, intensity_model, le_state

    # ── find training file ──
    candidates = [
        'training_data.csv',
        'Sample_arvyax_reflective_dataset_xlsx_-_Dataset_120.csv',
    ]
    train_path = next((f for f in candidates if os.path.exists(f)), None)
    if not train_path:
        print("⚠️  WARNING: training_data.csv not found — predictions will use rule-based fallback only.")
        return False

    print(f"📂 Loading training data from: {train_path}")
    train = pd.read_csv(train_path)
    print(f"   Rows: {len(train)}")

    X = build_features(train, fit=True)
    le_state      = LabelEncoder()
    y_state       = le_state.fit_transform(train['emotional_state'])
    y_intensity   = train['intensity'].values

    state_model     = GradientBoostingClassifier(n_estimators=300, learning_rate=0.08, max_depth=4, subsample=0.8, random_state=42)
    intensity_model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.08, max_depth=4, subsample=0.8, random_state=42)

    state_model.fit(X, y_state)
    intensity_model.fit(X, y_intensity)
    print("✅ Models trained successfully!")
    return True

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'arvyax_ui.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    journal_text    = data.get('journal_text', '')
    ambience_type   = data.get('ambience_type', 'forest')
    time_of_day     = data.get('time_of_day', 'morning')
    energy_level    = int(data.get('energy_level', 3))
    stress_level    = int(data.get('stress_level', 3))
    sleep_hours     = float(data.get('sleep_hours', 7))
    previous_mood   = data.get('previous_day_mood', 'mixed')
    face_hint       = data.get('face_emotion_hint', 'none')
    reflection_quality = data.get('reflection_quality', 'clear')
    duration_min    = float(data.get('duration_min', 15))

    # ── Build single-row dataframe ──
    row = pd.DataFrame([{
        'journal_text':      journal_text,
        'ambience_type':     ambience_type,
        'time_of_day':       time_of_day,
        'energy_level':      energy_level,
        'stress_level':      stress_level,
        'sleep_hours':       sleep_hours,
        'previous_day_mood': previous_mood,
        'face_emotion_hint': face_hint,
        'reflection_quality':reflection_quality,
        'duration_min':      duration_min,
    }])

    # ── Predict (ML model if available, else rule-based) ──
    if state_model is not None:
        X_input   = build_features(row, fit=False)
        proba     = state_model.predict_proba(X_input)[0]
        state_enc = state_model.predict(X_input)[0]
        state     = le_state.inverse_transform([state_enc])[0]
        intensity = int(intensity_model.predict(X_input)[0])
        confidence= round(float(proba.max()), 3)
        top2_diff = float(np.sort(proba)[-1] - np.sort(proba)[-2])
        uncertain = int(confidence < 0.40 or top2_diff < 0.10 or len(journal_text.split()) <= 5)
    else:
        # Fallback: pure rule-based
        state, confidence, uncertain = rule_based_predict(journal_text, stress_level, energy_level, previous_mood, sleep_hours)
        intensity = min(5, max(1, round((stress_level + (6 - energy_level)) / 2)))

    what, when = decision_engine(state, intensity, stress_level, energy_level, time_of_day)
    message    = generate_message(state, intensity, what, when, stress_level, energy_level, time_of_day)

    return jsonify({
        'predicted_state':     state,
        'predicted_intensity': intensity,
        'confidence':          confidence,
        'uncertain_flag':      uncertain,
        'what_to_do':          what,
        'when_to_do':          when,
        'supportive_message':  message,
    })

# ─────────────────────────────────────────────
# RULE-BASED FALLBACK (no training data)
# ─────────────────────────────────────────────
def rule_based_predict(text, stress, energy, prev_mood, sleep):
    t = text.lower()
    scores = {
        'calm':        sum(w in t for w in CALM_WORDS)*2     + (1.5 if stress<=2 else 0),
        'restless':    sum(w in t for w in RESTLESS_WORDS)*2 + (1 if stress>=3 else 0),
        'focused':     sum(w in t for w in FOCUSED_WORDS)*2  + (1 if energy>=4 else 0),
        'overwhelmed': sum(w in t for w in OVERWHELM_WORDS)*2+ (2 if stress>=4 else 0),
        'mixed':       sum(w in t for w in MIXED_WORDS)*2,
        'neutral':     sum(w in t for w in NEUTRAL_WORDS)*1.5,
    }
    if prev_mood in scores: scores[prev_mood] += 0.5
    sorted_s = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    total    = sum(scores.values()) or 1
    state    = sorted_s[0][0]
    conf     = round(min(0.9, sorted_s[0][1]/total + 0.15), 3)
    uncertain= int(conf < 0.40 or len(text.split()) <= 4)
    return state, conf, uncertain

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  🌿 ArvyaX Emotional Guidance System")
    print("="*50)
    train_model()
    print("\n🚀 Server starting at: http://localhost:5000")
    print("   Open this URL in your browser\n")
    app.run(debug=False, port=5000)
