from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def generate_semantic_names(file_system):
    print("\n[SEMANTIC NAMING]")
    if not file_system:
        print("No files loaded.")
        return file_system
        
    # Extract contents in order
    fids = list(file_system.keys())
    texts = [file_system[fid]['content'] for fid in fids]
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        for i, fid in enumerate(fids):
            # Sort TFIDF scores for this document
            row = tfidf_matrix.getrow(i).toarray()[0]
            top_indices = row.argsort()[-3:][::-1] # top 3 words
            
            top_words = [feature_names[idx].title() for idx in top_indices if row[idx] > 0]
            
            if len(top_words) >= 1:
                semantic_name = "_".join(top_words) + f"_{fid}"
            else:
                semantic_name = f"Unknown_Doc_{fid}"
                
            file_system[fid]['semantic_name'] = semantic_name
            original = file_system[fid]['original_name']
            
            print(f"{original} -> {semantic_name}")
            
    except ValueError:
        for fid in fids:
            file_system[fid]['semantic_name'] = f"Unknown_Doc_{fid}"
            original = file_system[fid]['original_name']
            print(f"{original} -> Unknown_Doc_{fid}")
        
    return file_system
