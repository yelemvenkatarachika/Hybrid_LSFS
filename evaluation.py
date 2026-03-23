from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
import pandas as pd

def evaluate_models(y_test, predictions_dict):
    eval_results = []
    confusion_matrices = {}
    
    for model_name, data in predictions_dict.items():
        y_pred = data['pred']
        latency = data['latency']
        
        # Calculate metrics
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)
        
        eval_results.append({
            'Model': model_name,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Accuracy': accuracy,
            'Latency (s)': latency
        })
        
        # Store confusion matrix
        confusion_matrices[model_name] = confusion_matrix(y_test, y_pred)
        
    return pd.DataFrame(eval_results), confusion_matrices
