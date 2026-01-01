import pickle
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

class ModelTrainer:
    def __init__(self, numeric_features, categorical_features):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

    def build_pipeline(self):
        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), self.numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), self.categorical_features)
        ])

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    def train(self, X_train, y_train):
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X_train, y_train)
        return self.pipeline

    def evaluate(self, X_test, y_test):
        predictions = self.pipeline.predict(X_test)
        return {
            "MAE": mean_absolute_error(y_test, predictions),
            "R2": r2_score(y_test, predictions)
        }

    def save_model(self, path="models/model.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.pipeline, f)
