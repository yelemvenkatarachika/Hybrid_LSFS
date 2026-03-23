import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove special characters and digits for clean words
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize by splitting and remove stopwords
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)

def preprocess_pairs(pairs):
    cleaned_pairs = []
    for t1, t2 in pairs:
        cleaned_pairs.append((clean_text(t1), clean_text(t2)))
    return cleaned_pairs

def preprocess_file_system(file_system):
    return {fname: clean_text(data['content']) for fname, data in file_system.items()}
