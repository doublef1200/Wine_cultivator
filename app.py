from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the model and scaler
model_path = os.path.join('model', 'wine_cultivar_model.pkl')
try:
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
        model = model_data['model']
        scaler = model_data['scaler']
        # features = model_data['features'] # Not strictly needed for prediction if order is known
except FileNotFoundError:
    print(f"Error: Model file not found at {model_path}. Please run model/model_development.py first.")
    model = None
    scaler = None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = ""
    if request.method == 'POST':
        if model is None:
            return render_template('index.html', prediction_text="Error: Model not loaded.")
        
        try:
            # Get values from form
            alcohol = float(request.form['alcohol'])
            malic_acid = float(request.form['malic_acid'])
            ash = float(request.form['ash'])
            alcalinity_of_ash = float(request.form['alcalinity_of_ash'])
            magnesium = float(request.form['magnesium'])
            total_phenols = float(request.form['total_phenols'])

            # Create input array
            input_features = np.array([[alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols]])
            
            # Scale input
            scaled_features = scaler.transform(input_features)
            
            # Predict
            prediction = model.predict(scaled_features)
            
            # Cultivars are 0, 1, 2 in sklearn dataset usually mapped to class_0, class_1, class_2
            # The target names were stored in model_development.py printed output, but usually:
            # 0 -> Class 0, 1 -> Class 1, 2 -> Class 2
            # Or formatted nicely:
            class_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
            predicted_class = class_map.get(prediction[0], f"Unknown ({prediction[0]})")
            
            prediction_text = f"Predicted Origin: {predicted_class}"
            
        except Exception as e:
            prediction_text = f"Error during prediction: {str(e)}"

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == '__main__':
    app.run(debug=True, port=8080)
