from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
model = pickle.load(open(model_path, 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form and convert to float
        features = [float(x) for x in request.form.values()]
        final_features = np.array([features])

        # Make prediction
        prediction = model.predict(final_features)
        result = "🧠 High Risk of Heart Disease" if prediction[0] == 1 else "💖 Low Risk of Heart Disease"

        return render_template('result.html', prediction_text=result)

    except Exception as e:
        return f"❌ Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
