from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load the trained model
with open("news_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    news = ""

    if request.method == "POST":
        news = request.form["news"]

        if news.strip():
            prediction = model.predict([news])[0]

    return render_template("index.html", prediction=prediction,news=news)

if __name__ == "__main__":
    app.run(debug=True)