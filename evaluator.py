import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sentence_transformers import SentenceTransformer, util
import time
import psutil
import json
import os

class Evaluator:
    def __init__(self):
        # Using a lightweight sentence-transformer for semantic similarity
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.results = []

    def get_memory_usage(self):
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024) # MB

    def calculate_similarity(self, text1, text2):
        if not text1 or not text2:
            return 0.0
        emb1 = self.embedder.encode(text1, convert_to_tensor=True)
        emb2 = self.embedder.encode(text2, convert_to_tensor=True)
        cos_sim = util.pytorch_cos_sim(emb1, emb2).item()
        return cos_sim

    def log_result(self, model_name, task, input_text, ground_truth, prediction, latency, memory):
        similarity = self.calculate_similarity(ground_truth, prediction)
        self.results.append({
            'model': model_name,
            'task': task,
            'input': input_text,
            'ground_truth': ground_truth,
            'prediction': prediction,
            'latency': latency,
            'memory_mb': memory,
            'similarity': similarity
        })

    def get_summary_metrics(self):
        if not self.results:
            return None
        
        df = pd.DataFrame(self.results)
        summary = []
        
        for model in df['model'].unique():
            model_df = df[df['model'] == model]
            
            # Simplified classification metrics (exact match vs semantic similarity)
            # For 2-3 word labels, exact match is hard, so we use similarity as a proxy
            avg_sim = model_df['similarity'].mean()
            avg_latency = model_df['latency'].mean()
            avg_memory = model_df['memory_mb'].mean()
            
            # Mocking P/R/F1 based on similarity threshold > 0.6
            y_true = [1] * len(model_df)
            y_pred = [1 if s > 0.6 else 0 for s in model_df['similarity']]
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
            
            summary.append({
                'Model': model,
                'Precision': p,
                'Recall': r,
                'F1 Score': f1,
                'Avg Similarity': avg_sim,
                'Avg Latency (s)': avg_latency,
                'Memory (MB)': avg_memory
            })
            
        return pd.DataFrame(summary)

    def export_results(self, filename="evaluation_results"):
        df = pd.DataFrame(self.results)
        df.to_csv(f"{filename}.csv", index=False)
        
        summary_df = self.get_summary_metrics()
        if summary_df is not None:
            summary_df.to_json(f"{filename}_summary.json", orient='records')
        
        print(f"Results exported to {filename}.csv and {filename}_summary.json")

if __name__ == "__main__":
    evaluator = Evaluator()
    evaluator.log_result("test_model", "labeling", "some text", "Ground Truth", "Predicted Label", 0.5, 100.0)
    print(evaluator.get_summary_metrics())
