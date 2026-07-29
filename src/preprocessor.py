"""
Data preprocessing: train/test split and scaling.
"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split features and target into train/test sets.
    
    Args:
        X: Features DataFrame
        y: Target Series
        test_size: Proportion of test set (default 0.2)
        random_state: Random seed for reproducibility (default 42)
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler (fit on train, transform both).
    
    Args:
        X_train: Training features
        X_test: Test features
    
    Returns:
        X_train_scaled, X_test_scaled, scaler (fitted scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler