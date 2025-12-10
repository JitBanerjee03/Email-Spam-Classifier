from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load the model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = [message]

    vect_data = vectorizer.transform(data)
    prediction = model.predict(vect_data)[0]

    if prediction == 1:
        result = "SPAM"
    else:
        result = "NOT SPAM"

    return render_template('index.html', prediction=result, message=message)


if __name__ == '__main__':
    app.run(debug=True)
