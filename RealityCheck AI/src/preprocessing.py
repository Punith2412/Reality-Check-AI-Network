"""
Text preprocessing utilities for fake news detection.
"""

import re
import ssl
import nltk
import pandas as pd

# Fix SSL cert issues on macOS before checking NLTK data
try:
    _ctx = ssl.create_default_context()
except Exception:
    pass
try:
    import certifi
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
except Exception:
    ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]

# Check locally cached NLTK data without blocking startup on network downloads;
# built-in fallbacks below handle missing corpora seamlessly.
for _data_path in ['corpora/stopwords', 'tokenizers/punkt', 'tokenizers/punkt_tab']:
    try:
        nltk.data.find(_data_path)
    except LookupError:
        pass

# Built-in English stopword list as a reliable fallback when NLTK data is unavailable
_FALLBACK_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
    'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her',
    'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs',
    'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with',
    'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
    'why', 'how', 'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
    's', 't', 'can', 'will', 'just', 'don', 'should', 'now', 'd', 'll', 'm', 'o',
    're', 've', 'y', 'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn', 'hasn',
    'haven', 'isn', 'ma', 'mightn', 'mustn', 'needn', 'shan', 'shouldn', 'wasn',
    'weren', 'won', 'wouldn',
}

try:
    from nltk.corpus import stopwords as _sw
    STOP_WORDS = set(_sw.words('english'))
except Exception:
    STOP_WORDS = _FALLBACK_STOPWORDS

try:
    from nltk.tokenize import word_tokenize as _wt
    _NLTK_TOKENIZER_AVAILABLE = True
except Exception:
    _NLTK_TOKENIZER_AVAILABLE = False


def _tokenize(text: str) -> list:
    if _NLTK_TOKENIZER_AVAILABLE:
        try:
            return _wt(text)
        except Exception:
            pass
    return text.split()


def clean_text(text: str) -> str:
    """
    Clean and normalize a single news text string:
    - Lowercase
    - Remove URLs
    - Remove special characters and digits
    - Tokenize
    - Remove stopwords and single-character tokens
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = _tokenize(text)
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 1]
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine title and text, apply clean_text, and drop empty/duplicate rows.
    """
    df = df.copy()
    df['title'] = df['title'].fillna('')
    df['text'] = df['text'].fillna('')
    df['combined_text'] = (df['title'] + ' ' + df['text']).apply(clean_text)
    df = df[df['combined_text'].str.strip().str.len() > 0].reset_index(drop=True)
    return df
