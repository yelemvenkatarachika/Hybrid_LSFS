from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import clean_text
import sys

def semantic_search(query, vectorizer, tfidf_matrix, filenames, top_k=3):
    print(f"\n[SEARCH] Query: '{query}'")
    cleaned_query = clean_text(query)
    
    # If the user enters a completely empty query or stopword-only query
    if not cleaned_query:
        print("Search query too simple or empty after cleaning.")
        return []
        
    query_vec = vectorizer.transform([cleaned_query])
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
    
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    print(f"Top {top_k} Results:")
    for idx in top_indices:
        print(f"  {filenames[idx]} \t-> Score: {similarities[idx]:.4f}")
        
    return [{'File': filenames[idx], 'Score': similarities[idx]} for idx in top_indices]

def run_prompt_search(vectorizer, tfidf_matrix, filenames):
    try:
        # We explicitly flush output so standard prompt shows in CLI correctly
        sys.stdout.flush()
        query = input("Enter search query (or press Enter to skip): ").strip()
    except EOFError:
        query = ""
        print("Enter search query (or press Enter to skip): [Skipped, no input stream]")
        
    if query:
        semantic_search(query, vectorizer, tfidf_matrix, filenames, top_k=3)
    else:
        print("Skipping search execution.")
