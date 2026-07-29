"""
Data loading and cleaning module.
"""
import pandas as pd

def load_data(url: str) -> pd.DataFrame:
    """Load dataset from a given URL."""
    return pd.read_csv(url)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unnecessary columns, convert types, and handle missing values."""
    df = df.drop(columns=['customerID'])
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])
    return df

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical variables."""
    return pd.get_dummies(df, drop_first=True)

def get_clean_encoded_data(url: str) -> pd.DataFrame:
    """Complete data preparation pipeline."""
    df = load_data(url)
    df = clean_data(df)
    df_encoded = encode_categorical(df)
    return df_encoded