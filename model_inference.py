import pickle
import pandas as pd

class ModelInference:
    def __init__(self, model_path="models/model.pkl"):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self, input_data: dict) -> float:
        df = pd.DataFrame([input_data])
        prediction = self.model.predict(df)[0]
        return float(prediction)
