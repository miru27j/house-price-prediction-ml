from flask import Flask, render_template, request
from model_inference import ModelInference

app = Flask(__name__)
model = ModelInference()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = {
        "area": float(request.form["area"]),
        "bedrooms": int(request.form["bedrooms"]),
        "bathrooms": int(request.form["bathrooms"]),
        "age": int(request.form["age"]),
        "location": request.form["location"],
        "property_type": request.form["property_type"]
    }

    prediction = model.predict(data)
    return render_template("result.html", prediction=round(prediction, 2))

if __name__ == "__main__":
    app.run(debug=True)
