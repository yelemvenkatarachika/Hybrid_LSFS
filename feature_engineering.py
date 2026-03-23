from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def extract_file_features(cleaned_file_system):
    vectorizer = TfidfVectorizer(max_features=500)
    filenames = list(cleaned_file_system.keys())
    texts = list(cleaned_file_system.values())
    
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix, filenames

def extract_pair_features(pairs, vectorizer):
    features = []
    cos_similarities = []
    
    for t1, t2 in pairs:
        vec1 = vectorizer.transform([t1]).toarray()[0]
        vec2 = vectorizer.transform([t2]).toarray()[0]
        
        diff = np.abs(vec1 - vec2)
        prod = vec1 * vec2
        combined_features = np.concatenate([diff, prod])
        features.append(combined_features)
        
        sim = cosine_similarity([vec1], [vec2])[0][0]
        cos_similarities.append(sim)
        
    return np.array(features), np.array(cos_similarities)
