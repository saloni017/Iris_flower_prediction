from flask import Flask,render_template,request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("iris_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict',methods=["POST"])
def predict():
    sepal_length = float(request.form['sepal_length'])
    sepal_width = float(request.form['sepal_width'])
    petal_length = float(request.form['petal_length'])
    petal_width = float(request.form['petal_width'])


    input_data = np.array([[sepal_length,sepal_width,petal_length,petal_width]])

    prediction = model.predict(input_data)[0]

    species = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    prediction = model.predict(input_data)[0]
    output = f"Predicted Species: {species[prediction]}"

    return render_template("index.html", prediction_text=output)


if __name__ == "__main__":
    app.run(debug=True)