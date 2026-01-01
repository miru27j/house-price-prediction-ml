import pandas as pd
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self):
        self.numeric_features = ["area", "bedrooms", "bathrooms", "age"]
        self.categorical_features = ["location", "property_type"]

    def load_data(self, path: str) -> pd.DataFrame:
        return pd.read_csv(path)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates()
        df = df.dropna()
        return df

    def split_data(self, df: pd.DataFrame):
        X = df.drop("price", axis=1)
        y = df["price"]
        return train_test_split(X, y, test_size=0.2, random_state=42)
