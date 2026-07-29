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