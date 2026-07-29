"""
Model evaluation and comparison.
"""
import time
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score

def evaluate_model(model, X_train, y_train, X_test, y_test, model_name, use_scaled=False):
    """Train and evaluate a single model."""
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    
    results = {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision (Churn)": round(precision_score(y_test, y_pred), 4),
        "Recall (Churn)": round(recall_score(y_test, y_pred), 4),
        "F1 (Churn)": round(f1_score(y_test, y_pred), 4),
        "Train Time (s)": round(train_time, 4)
    }
    
    try:
        cv_recall = cross_val_score(model, X_train, y_train, cv=5, scoring='recall').mean()
        results["CV Recall"] = round(cv_recall, 4)
    except:
        results["CV Recall"] = None
    
    return results

def compare_models(models_dict, X_train, X_test, y_train, y_test, X_train_scaled=None, X_test_scaled=None):
    """
    Compare multiple models.
    models_dict can be:
        - dict of model objects: {"LogisticRegression": LogisticRegression(...)}
        - OR dict of config dicts: {"LogisticRegression": {"model": ..., "use_scaled": True/False}}
    """
    results_list = []
    
    for name, config in models_dict.items():
        # بررسی می‌کنیم که config یک دیکشنری با کلید 'model' باشد یا نه
        if isinstance(config, dict) and 'model' in config:
            model = config['model']
            use_scaled = config.get('use_scaled', False)
        else:
            # اگر مستقیماً خود مدل بود
            model = config
            use_scaled = False
        
        if use_scaled and X_train_scaled is not None:
            X_train_data = X_train_scaled
            X_test_data = X_test_scaled
        else:
            X_train_data = X_train
            X_test_data = X_test
        
        result = evaluate_model(model, X_train_data, y_train, X_test_data, y_test, name)
        results_list.append(result)
    
    return pd.DataFrame(results_list)