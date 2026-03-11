from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    text = request.form['resume']

    vect = vectorizer.transform([text])

    prediction = model.predict(vect)

    return render_template("index.html",
                           prediction_text="Personality: "+prediction[0])

if __name__ == "__main__":
    app.run(debug=True)