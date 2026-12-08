"""Shared text preprocessing and in-memory prediction."""
import re
import unicodedata
from pathlib import Path
import joblib
ROOT = Path(__file__).resolve().parent
MAX_CHARS = 10000

def normalize_text(text):
    """Preserve words; normalize case, Unicode and repeated whitespace."""
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def preprocess(text):
    """Normalize variable URLs and long number sequences into common tokens."""
    text = normalize_text(text)
    text = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', text)
    return re.sub(r'\b\d{4,}\b', ' numbertoken ', text)

def load_model(path=ROOT / 'results' / 'model.joblib'):
    # Joblib files are executable pickle data. Only load locally generated files.
    return joblib.load(path)

def predict_messages(model, messages):
    """Return predictions without saving or echoing SMS text."""
    if not isinstance(messages, list) or not 1 <= len(messages) <= 500:
        raise ValueError('Provide between 1 and 500 messages.')
    for text in messages:
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Each SMS must contain non-blank text.')
        if len(text) > MAX_CHARS:
            raise ValueError(f'Each SMS must be at most {MAX_CHARS} characters.')
    labels = model.predict(messages)
    results = [{'label': str(label)} for label in labels]
    # A probability or margin is a model score, not verified real-world certainty.
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(messages)
        idx = list(model.classes_).index('spam')
        for result, probs in zip(results, probabilities):
            result.update(score=round(float(probs[idx]), 4), score_type='Spam model probability')
    elif hasattr(model, 'decision_function'):
        for result, margin in zip(results, model.decision_function(messages)):
            result.update(score=round(float(margin), 4), score_type='Decision margin (positive = spam)')
    return results
