from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None
    if request.method == "POST":
        try:
            cgpa = float(request.form["cgpa"])
            iq = float(request.form["iq"])
            data = pd.DataFrame([[cgpa, iq]], columns=["cgpa", "iq"])
            pred = int(model.predict(data)[0])
            prob = float(model.predict_proba(data)[0][1])
            result = {"placed": pred == 1, "prob": round(prob * 100, 1)}
        except ValueError:
            error = "Please enter valid numbers."
    return render_template("index.html", result=result, error=error)

if __name__ == "__main__":
    app.run(debug=True)