import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

class VisEngine:
    def __init__(self, style="whitegrid"):
        sns.set_style(style)
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12

    def plot_accuracy_comparison(self, df, save_path="accuracy_comparison.png"):
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='F1 Score', data=df, palette='viridis')
        plt.title('LLM Accuracy Comparison (F1 Score)')
        plt.ylim(0, 1.1)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    def plot_latency_comparison(self, df, save_path="latency_comparison.png"):
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='Avg Latency (s)', data=df, palette='magma')
        plt.title('Latency Comparison (Seconds)')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    def plot_similarity_comparison(self, df, save_path="similarity_comparison.png"):
        plt.figure(figsize=(10, 6))
        sns.lineplot(x='Model', y='Avg Similarity', data=df, marker='o', color='teal')
        plt.title('Semantic Similarity Score Comparison')
        plt.ylim(0, 1.1)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    def plot_memory_usage(self, df, save_path="memory_usage.png"):
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='Memory (MB)', data=df, palette='rocket')
        plt.title('Memory Consumption Comparison')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred, labels, save_path="confusion_matrix.png"):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix for Duplicate Detection')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

if __name__ == "__main__":
    # Mock data for testing
    data = {
        'Model': ['Llama3', 'Mistral', 'Phi3', 'Gemma', 'BART', 'Flan-T5'],
        'F1 Score': [0.85, 0.82, 0.78, 0.75, 0.88, 0.70],
        'Avg Latency (s)': [1.2, 1.5, 0.5, 0.8, 0.3, 0.4],
        'Avg Similarity': [0.9, 0.85, 0.8, 0.78, 0.92, 0.72],
        'Memory (MB)': [4096, 4096, 2048, 2048, 1024, 1024]
    }
    df = pd.DataFrame(data)
    vis = VisEngine()
    vis.plot_accuracy_comparison(df)
    vis.plot_latency_comparison(df)
    vis.plot_similarity_comparison(df)
    vis.plot_memory_usage(df)
    print("Graphs generated.")
