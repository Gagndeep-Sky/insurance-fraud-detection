from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/fraud_model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

FEATURE_NAMES = [
    'months_as_customer', 'age', 'policy_state', 'policy_csl',
    'policy_deductable', 'policy_annual_premium', 'umbrella_limit',
    'insured_sex', 'insured_education_level', 'insured_occupation',
    'insured_hobbies', 'insured_relationship', 'capital-gains',
    'capital-loss', 'incident_type', 'collision_type',
    'incident_severity', 'authorities_contacted', 'incident_city',
    'incident_hour_of_the_day', 'number_of_vehicles_involved',
    'property_damage', 'bodily_injuries', 'witnesses',
    'police_report_available', 'total_claim_amount', 'injury_claim',
    'property_claim', 'vehicle_claim', 'auto_make',
    'auto_model', 'auto_year'
]

@app.route("/")
def home():
    return render_template("index.html", features=FEATURE_NAMES)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_values = []

        for feature in FEATURE_NAMES:
            value = float(request.form[feature])
            input_values.append(value)

        input_array = np.array(input_values).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)

        result = "Fraud Claim ❌" if prediction[0] == 1 else "Legitimate Claim ✅"

        return render_template(
            "index.html",
            features=FEATURE_NAMES,
            prediction_text=result
        )

    except Exception as e:
        print("ERROR:", e)
        return render_template(
            "index.html",
            features=FEATURE_NAMES,
            prediction_text="Error in input values"
        )

if __name__ == "__main__":
    app.run(debug=True)
