from file_loader import load_user_folder, generate_ml_pairs
from preprocessing import preprocess_file_system, preprocess_pairs
from feature_engineering import extract_file_features, extract_pair_features
from semantic_naming import generate_semantic_names
from duplicate_detection import detect_duplicates
from search import run_prompt_search
from models import run_models
from evaluation import evaluate_models
from visualization import generate_outputs
from sklearn.model_selection import train_test_split

def main():
    file_system = load_user_folder()
    
    if not file_system:
        return
        
    pairs, labels = generate_ml_pairs(file_system, num_samples=100)
    file_system = generate_semantic_names(file_system)
    
    cleaned_file_system = preprocess_file_system(file_system)
    cleaned_pairs = preprocess_pairs(pairs)
    
    vectorizer, tfidf_matrix, filenames = extract_file_features(cleaned_file_system)
    
    if pairs:
        X_features, cos_similarities = extract_pair_features(cleaned_pairs, vectorizer)
        
    detect_duplicates(tfidf_matrix, filenames, threshold=0.75)
    
    run_prompt_search(vectorizer, tfidf_matrix, filenames)
    
    if pairs and len(pairs) > 3:
        try:
            X_train, X_test, y_train, y_test, cos_train, cos_test = train_test_split(
                X_features, labels, cos_similarities, test_size=0.3, random_state=42
            )
            predictions = run_models(X_train, X_test, cos_train, cos_test, y_train, y_test)
            results_df, conf_matrices = evaluate_models(y_test, predictions)
            generate_outputs(results_df, conf_matrices)
        except Exception:
            pass # Failsafe if not enough labels in random generated sets

if __name__ == "__main__":
    main()

