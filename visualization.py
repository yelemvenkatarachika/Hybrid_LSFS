import matplotlib.pyplot as plt
import os

def save_plot(df, metric, filename, ylabel):
    # Ensure results directory exists
    os.makedirs('results', exist_ok=True)
    
    plt.figure()
    # Using matplotlib default styling as requested
    plt.bar(df['Model'], df[metric])
    plt.xlabel('Models')
    plt.ylabel(ylabel)
    plt.title(f'Model Comparison: {metric}')
    plt.tight_layout()
    plt.savefig(f'results/{filename}')
    plt.close()

def generate_outputs(df_results, confusion_matrices):
    os.makedirs('results', exist_ok=True)
    
    # Save CSV
    df_results.to_csv('results/results.csv', index=False)
    
    # Print Table
    print("\n" + "="*70)
    print("MODEL COMPARISON RESULTS")
    print("="*70)
    print(df_results.to_string(index=False))
    print("="*70)
    
    # Print Confusion Matrices (Bonus)
    print("\nCONFUSION MATRICES:")
    for model_name, cm in confusion_matrices.items():
        print(f"{model_name}:\n{cm}\n")
    
    # Generate Graphs
    save_plot(df_results, 'F1-Score', 'f1_graph.png', 'F1-Score')
    save_plot(df_results, 'Accuracy', 'accuracy_graph.png', 'Accuracy')
    save_plot(df_results, 'Latency (s)', 'latency_graph.png', 'Latency in Seconds')
