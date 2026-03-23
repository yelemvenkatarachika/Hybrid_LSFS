from sklearn.ensemble import RandomForestClassifier
import numpy as np
import time

class BaselineModel:
    """Model 1: Baseline using only cosine similarity and a threshold."""
    def __init__(self, threshold=0.3):
        self.threshold = threshold
        
    def predict(self, cos_similarities):
        return (cos_similarities >= self.threshold).astype(int)

class MLModel:
    """Model 2: Machine Learning model using Random Forest on TF-IDF difference features."""
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        
    def predict(self, X_test):
        return self.model.predict(X_test)

class ProposedModel:
    """Model 3: Proposed hybrid model using both TF-IDF features and cosine similarity."""
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def train(self, X_train, cos_train, y_train):
        # Combine TF-IDF features with cosine similarity as an extra feature column
        X_combined = np.column_stack((X_train, cos_train))
        self.model.fit(X_combined, y_train)
        
    def predict(self, X_test, cos_test):
        X_combined = np.column_stack((X_test, cos_test))
        return self.model.predict(X_combined)

def run_models(X_train, X_test, cos_train, cos_test, y_train, y_test):
    results = {}
    
    # --- Model 1: Baseline ---
    baseline = BaselineModel(threshold=0.3) 
    start_time = time.time()
    y_pred_base = baseline.predict(cos_test)
    latency_base = time.time() - start_time
    results['Baseline'] = {'pred': y_pred_base, 'latency': latency_base}
    
    # --- Model 2: ML Model ---
    ml_model = MLModel()
    ml_model.train(X_train, y_train)
    start_time = time.time()
    y_pred_ml = ml_model.predict(X_test)
    latency_ml = time.time() - start_time
    results['ML Model'] = {'pred': y_pred_ml, 'latency': latency_ml}
    
    # --- Model 3: Proposed Hybrid Model ---
    proposed = ProposedModel()
    proposed.train(X_train, cos_train, y_train)
    start_time = time.time()
    y_pred_prop = proposed.predict(X_test, cos_test)
    latency_prop = time.time() - start_time
    results['Proposed Hybrid'] = {'pred': y_pred_prop, 'latency': latency_prop}
    
    return results
