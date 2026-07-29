"""
Model definitions and hyperparameter optimization.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
import optuna

def get_baseline_models():
    """
    Return a dictionary of baseline models with their configurations.
    
    Each model is a dict with:
        - 'model': the scikit-learn estimator
        - 'use_scaled': whether to use scaled data (True for linear models)
    """
    models = {
        "Logistic Regression": {
            "model": LogisticRegression(C=43.35, solver='lbfgs', penalty='l2', max_iter=2000, random_state=42),
            "use_scaled": True
        },
        "Random Forest": {
            "model": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
            "use_scaled": False
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(max_depth=8, random_state=42),
            "use_scaled": False
        }
    }
    
    # Optionally add XGBoost if available
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = {
            "model": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                   random_state=42, use_label_encoder=False, eval_metric='logloss'),
            "use_scaled": False
        }
    except ImportError:
        pass
    
    return models

def optimize_hyperparameters(X_train, y_train, n_trials=15):
    """Run Optuna to find best hyperparameters for Logistic Regression."""
    def objective(trial):
        solver = trial.suggest_categorical('solver', ['liblinear', 'lbfgs', 'saga'])
        
        if solver == 'liblinear':
            C = trial.suggest_float('C', 0.01, 10.0, log=True)
            penalty = 'l2'
        elif solver == 'lbfgs':
            C = trial.suggest_float('C', 0.001, 100.0, log=True)
            penalty = 'l2'
        else:  # saga
            C = trial.suggest_float('C', 0.01, 10.0, log=True)
            penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
        
        model = LogisticRegression(
            C=C, solver=solver, penalty=penalty,
            max_iter=2000, random_state=42
        )
        
        try:
            recall = cross_val_score(model, X_train, y_train, cv=3, scoring='recall').mean()
            return recall
        except:
            return 0.0
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value