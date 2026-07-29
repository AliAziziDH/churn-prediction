"""
Visualization utilities.
"""
import matplotlib.pyplot as plt
import numpy as np

def plot_comparison(results_df, save_path="model_comparison.png"):
    """
    Create and save comparison charts for model evaluation.
    
    Args:
        results_df: DataFrame containing model comparison results
        save_path: Path to save the output image (default: model_comparison.png)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Model Comparison for Customer Churn Prediction", fontsize=14)
    
    # Chart 1: Accuracy vs Recall
    ax1 = axes[0]
    x = np.arange(len(results_df))
    width = 0.35
    ax1.bar(x - width/2, results_df["Accuracy"], width, label="Accuracy", color='skyblue')
    ax1.bar(x + width/2, results_df["Recall (Churn)"], width, label="Recall (Churn)", color='salmon')
    ax1.set_xlabel("Model")
    ax1.set_ylabel("Score")
    ax1.set_title("Accuracy vs Recall")
    ax1.set_xticks(x)
    ax1.set_xticklabels(results_df["Model"], rotation=15)
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Chart 2: Precision, F1, and CV Recall
    ax2 = axes[1]
    ax2.bar(x - width, results_df["Precision (Churn)"], width/2, label="Precision", color='lightgreen')
    ax2.bar(x, results_df["F1 (Churn)"], width/2, label="F1", color='gold')
    
    if "CV Recall" in results_df.columns:
        ax2.bar(x + width, results_df["CV Recall"], width/2, label="CV Recall", color='orchid')
    
    ax2.set_xlabel("Model")
    ax2.set_ylabel("Score")
    ax2.set_title("Precision, F1, and CV Recall")
    ax2.set_xticks(x)
    ax2.set_xticklabels(results_df["Model"], rotation=15)
    ax2.legend()
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Comparison chart saved as '{save_path}'")


def plot_feature_importance(model, feature_names, save_path="feature_importance.png", top_n=15):
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: A trained tree-based model (RandomForest, XGBoost, etc.)
        feature_names: List of feature names
        save_path: Path to save the output image
        top_n: Number of top features to display
    """
    # Check if model has feature_importances_
    if not hasattr(model, 'feature_importances_'):
        print("⚠️ Model does not have feature_importances_ attribute. Skipping.")
        return
    
    importances = model.feature_importances_
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    # Create horizontal bar chart
    plt.figure(figsize=(10, 8))
    plt.barh(top_features, top_importances, color='teal')
    plt.xlabel("Importance Score")
    plt.title(f"Top {top_n} Feature Importances")
    plt.gca().invert_yaxis()  # Most important at the top
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Feature importance chart saved as '{save_path}'")