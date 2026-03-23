from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import os

def detect_duplicates(tfidf_matrix, filenames, threshold=0.75):
    cos_sim_matrix = cosine_similarity(tfidf_matrix)
    
    detected_duplicates = []
    
    for i in range(len(filenames)):
        for j in range(i+1, len(filenames)):
            sim = cos_sim_matrix[i, j]
            if sim >= threshold:
                detected_duplicates.append({
                    'File 1': filenames[i],
                    'File 2': filenames[j],
                    'Similarity': sim
                })
                
    detected_duplicates = sorted(detected_duplicates, key=lambda x: x['Similarity'], reverse=True)
    df = pd.DataFrame(detected_duplicates)
    
    os.makedirs('results', exist_ok=True)
    if not df.empty:
        df.to_csv('results/duplicates.csv', index=False)
    else:
        pd.DataFrame(columns=['File 1', 'File 2', 'Similarity']).to_csv('results/duplicates.csv', index=False)
        
    print(f"[DUPLICATE DETECTION] {len(detected_duplicates)} duplicates detected out of {len(filenames)} files.")
    if detected_duplicates:
        for d in detected_duplicates[:10]: 
            print(f"{d['File 1']} & {d['File 2']} \t-> Similarity: {d['Similarity']:.4f} \t-> DUPLICATE")
            
    return detected_duplicates
