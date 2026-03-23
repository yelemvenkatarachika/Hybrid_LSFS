def print_summary(df_results):
    baseline_f1 = df_results.loc[df_results['Model'] == 'Baseline', 'F1-Score'].values[0]
    proposed_f1 = df_results.loc[df_results['Model'] == 'Proposed Hybrid', 'F1-Score'].values[0]
    
    print("\n" + "*"*50)
    if proposed_f1 > baseline_f1:
        improvement = ((proposed_f1 - baseline_f1) / max(baseline_f1, 0.0001)) * 100
        print(f"CONCLUSION: Proposed model improves F1-score by {improvement:.2f}% over baseline.")
    else:
        print("CONCLUSION: Proposed model did not significantly improve over baseline in this run.")
    print("*"*50 + "\n")
        
def log_step(step_name):
    print(f"\n---> {step_name} <---")
