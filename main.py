"""
Main entry point for the customer churn prediction project.
"""
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import get_clean_encoded_data
from src.preprocessor import split_data, scale_features
from src.models import get_baseline_models
from src.evaluator import compare_models
from src.visualizer import plot_comparison, plot_feature_importance

def main():
    """Run the entire pipeline."""
    print("="*70)
    print("🔄 Loading and preparing data...")
    
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df_encoded = get_clean_encoded_data(url)
    
    X = df_encoded.drop(columns=['Churn_Yes'])
    y = df_encoded['Churn_Yes']
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)
    
    print(f"✅ Data ready: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples")
    
    models = get_baseline_models()
    print(f"✅ Loaded {len(models)} models for comparison")
    
    print("\n" + "="*70)
    print("📊 Training and evaluating models...")
    results_df = compare_models(
        models, 
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled
    )
    
    print("\n" + "="*70)
    print("📊 COMPARISON TABLE")
    print("="*70)
    print(results_df.to_string(index=False))
    
    best_idx = results_df["Recall (Churn)"].idxmax()
    best_model = results_df.loc[best_idx, "Model"]
    best_recall = results_df.loc[best_idx, "Recall (Churn)"]
    
    print("\n" + "="*70)
    print(f"🏆 BEST MODEL FOR CHURN RECALL: '{best_model}' (Recall: {best_recall:.4f})")
    print("="*70)
    
    plot_comparison(results_df)
    
    print("\n📝 Summary for README:")
    print(f"- Best model (by Recall): {best_model} (Recall: {best_recall:.4f})")
    print(f"- Best Accuracy: {results_df['Accuracy'].max():.4f} (from {results_df.loc[results_df['Accuracy'].idxmax(), 'Model']})")
    best_time = results_df.loc[results_df['Train Time (s)'].idxmin(), 'Model']
    print(f"- Fastest model: {best_time} ({results_df['Train Time (s)'].min():.2f}s)")

        # 7. Feature Importance (for the best model if it's tree-based)
    print("\n" + "="*70)
    print("📊 Feature Importance Analysis")
    print("="*70)
    
    # Find the best tree-based model (Random Forest or XGBoost)
    best_tree_model = None
    best_tree_name = None
    for name, config in models.items():
        if name in ["Random Forest", "XGBoost", "Decision Tree"]:
            if best_tree_model is None:
                best_tree_model = config["model"]
                best_tree_name = name
                break
    
    if best_tree_model is not None and hasattr(best_tree_model, 'feature_importances_'):
        # Get feature names from the training data
        feature_names = X_train.columns.tolist()
        plot_feature_importance(best_tree_model, feature_names)
        print(f"✅ Feature importance calculated using '{best_tree_name}'")
    else:
        print("⚠️ No tree-based model available for feature importance.")
        
if __name__ == "__main__":
    main()