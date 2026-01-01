def test_prediction_positive():
    from src.model_inference import ModelInference
    model = ModelInference()
    sample = {
        "area": 1000,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 5,
        "location": "City Center",
        "property_type": "Apartment"
    }
    assert model.predict(sample) > 0
