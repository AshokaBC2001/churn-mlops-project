from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import joblib
import pandas as pd
import json
import os
from openai import OpenAI
from openai import RateLimitError

app = FastAPI()

# --------------------------------------------------
# LOAD TRAINED ARTIFACTS
# --------------------------------------------------
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

with open("models/feature_columns.json", "r") as f:
    feature_columns = json.load(f)


# --------------------------------------------------
# LLM CLIENT
# --------------------------------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_retention_message(tenure, contract, monthly):
    prompt = f"""
    A telecom customer is predicted to churn.

    Customer details:
    Tenure: {tenure} months
    Contract: {contract}
    Monthly Charges: {monthly}

    Generate a short personalized retention offer (Use maximum 25 words)
    to convince the customer to stay. Offer discounts
    or service upgrades.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    
    except RateLimitError:
        return "We value you as a customer. Contact support for special offers"


# --------------------------------------------------
# SIMPLE HTML UI
# --------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>Customer Churn Prediction</title>
        <style>
            body {
                font-family: Calibri,'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #012a4a, #468faf);
                margin: 0;
                padding: 0;
            }

            .wrapper {
                max-width: 1100px;
                margin: 40px auto;
                background: #ffffff;
                padding: 35px;
                border-radius: 20px;
                box-shadow: 0 15px 40px rgba(0,0,0,0.25);
            }

            h2 {
                text-align: center;
                color: #012a4a;
                margin-bottom: 30px;
                font-size: 28px;
            }

            form {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 18px;
            }

            .field {
                display: flex;
                flex-direction: column;
            }

            label {
                font-size: 15px;
                font-weight: 600;
                margin-bottom: 5px;
                color: #012a4a;
            }

            input {
                padding: 10px;
                border-radius: 10px;
                border: 1px solid #ddd;
                font-size: 14px;
                transition: all 0.3s ease;
            }

            input:focus {
                border-color: #61a5c2;
                outline: none;
                box-shadow: 0 0 8px rgba(97,165,194,0.5);
            }

            .submit-container {
                grid-column: 1 / -1;
                text-align: center;
                margin-top: 15px;
            }

            .submit-btn {
                background: #012a4a;
                color: white;
                padding: 14px 40px;
                border: none;
                border-radius: 12px;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
                transition: 0.3s ease;
            }

            .submit-btn:hover {
                background: #61a5c2;
                transform: translateY(-2px);
                box-shadow: 0 8px 20px rgba(0,0,0,0.2);
            }

            small {
                color: #012a4a;
                font-size: 12px;
                display: block;
                margin-top: 4px;
                opacity: 0.85;
                font-style: italic;
            }

            .footer-text {
                text-align: center;
                margin-top: 20px;
                font-size: 13px;
                color: #555;
            }
        </style>
    </head>

    <body>
        <div class="wrapper">
            <h2>Customer Churn Prediction</h2>

            <form action="/predict" method="post">

                <div class="field">
                    <label>Gender</label>
                    <small>(Male / Female)</small>
                    <input name="gender">
                </div>

                <div class="field">
                    <label>Senior Citizen</label>
                    <small>(1 = Yes, 0 = No)</small>
                    <input name="SeniorCitizen">
                </div>

                <div class="field">
                    <label>Partner</label>
                    <small>(Yes / No)</small>
                    <input name="Partner">
                </div>

                <div class="field">
                    <label>Dependents</label>
                    <small>(Yes / No)</small>
                    <input name="Dependents">
                </div>

                <div class="field">
                    <label>Tenure</label>
                    <small>(Months)</small>
                    <input name="tenure">
                </div>

                <div class="field">
                    <label>Phone Service</label>
                    <small>(Yes / No)</small>
                    <input name="PhoneService">
                </div>

                <div class="field">
                    <label>Multiple Lines</label>
                    <small>(Yes / No / No Phone Service)</small>
                    <input name="MultipleLines">
                </div>

                <div class="field">
                    <label>Internet Service</label>
                    <small>(DSL / Fiber Optic / No)</small>
                    <input name="InternetService">
                </div>

                <div class="field">
                    <label>Online Security</label>
                    <small>(Yes / No / No Internet Service)</small>
                    <input name="OnlineSecurity">
                </div>

                <div class="field">
                    <label>Online Backup</label>
                    <small>(Yes / No / No Internet Service)</small>
                    <input name="OnlineBackup">
                </div>

                <div class="field">
                    <label>Device Protection</label>
                    <small>(Yes / No / No Internet Service)</small>
                    <input name="DeviceProtection">
                </div>

                <div class="field">
                    <label>Tech Support</label>
                    <small>(Yes / No / No Internet Service)</small>
                    <input name="TechSupport">
                </div>

                <div class="field">
                    <label>Streaming TV</label>
                    <small>(Yes / No / No Internet Service)</small>
                    <input name="StreamingTV">
                </div>

                <div class="field">
                    <label>Streaming Movies</label>
                    <small>(Yes / No / No Internet Service)</small>
                    <input name="StreamingMovies">
                </div>

                <div class="field">
                    <label>Contract</label>
                    <small>(Month-to-Month / One Year / Two Year)</small>
                    <input name="Contract">
                </div>

                <div class="field">
                    <label>Paperless Billing</label>
                    <small>(Yes / No)</small>
                    <input name="PaperlessBilling">
                </div>

                <div class="field">
                    <label>Payment Method</label> 
                    <small>(Electronic Check / Mailed Check / Bank Transfer (Automatic) / Credit Card (Automatic))</small>
                    <input name="PaymentMethod">
                </div>

                <div class="field">
                    <label>Monthly Charges</label>
                    <input name="MonthlyCharges">
                </div>

                <div class="field">
                    <label>Total Charges</label>
                    <input name="TotalCharges">
                </div>

                <div class="submit-container">
                    <input type="submit" value="Predict Churn" class="submit-btn">
                </div>

            </form>

            <div class="footer-text">
                Fill customer information to predict churn probability
            </div>
        </div>
    </body>
    </html>
    """


# --------------------------------------------------
# PREDICTION LOGIC
# --------------------------------------------------
@app.post("/predict", response_class=HTMLResponse)
def predict(
    gender: str = Form(...),
    SeniorCitizen: int = Form(...),
    Partner: str = Form(...),
    Dependents: str = Form(...),
    tenure: int = Form(...),
    PhoneService: str = Form(...),
    MultipleLines: str = Form(...),
    InternetService: str = Form(...),
    OnlineSecurity: str = Form(...),
    OnlineBackup: str = Form(...),
    DeviceProtection: str = Form(...),
    TechSupport: str = Form(...),
    StreamingTV: str = Form(...),
    StreamingMovies: str = Form(...),
    Contract: str = Form(...),
    PaperlessBilling: str = Form(...),
    PaymentMethod: str = Form(...),
    MonthlyCharges: float = Form(...),
    TotalCharges: float = Form(...)
):

    # ---------------------------------------------
    # CREATE DATAFRAME
    # ---------------------------------------------
    data = pd.DataFrame([{
        "gender": gender.strip().lower(),
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner.strip().lower(),
        "Dependents": Dependents.strip().lower(),
        "tenure": tenure,
        "PhoneService": PhoneService.strip().lower(),
        "MultipleLines": MultipleLines.strip().lower(),
        "InternetService": InternetService.strip().lower(),
        "OnlineSecurity": OnlineSecurity.strip().lower(),
        "OnlineBackup": OnlineBackup.strip().lower(),
        "DeviceProtection": DeviceProtection.strip().lower(),
        "TechSupport": TechSupport.strip().lower(),
        "StreamingTV": StreamingTV.strip().lower(),
        "StreamingMovies": StreamingMovies.strip().lower(),
        "Contract": Contract.strip().lower(),
        "PaperlessBilling": PaperlessBilling.strip().lower(),
        "PaymentMethod": PaymentMethod.strip().lower(),
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

     # ✅ PRINT HEAD
    print("\n===== DATA HEAD =====")
    print(data.head())

    # ✅ PRINT SUM
    print("\n===== DATA SUM =====")
    print(data.sum(numeric_only=True))

    # ---------------------------------------------
    # BINARY ENCODING
    # ---------------------------------------------
    binary_map = {
        "yes": 1,
        "no": 0,
        "male": 1,
        "female": 0
    }

    binary_columns = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling"
    ]

    for col in binary_columns:
        data[col] = data[col].map(binary_map)

    # ---------------------------------------------
    # ONE-HOT ENCODING
    # ---------------------------------------------
    data = pd.get_dummies(data)

    # ---------------------------------------------
    # ALIGN WITH TRAINING FEATURES
    # ---------------------------------------------
    for col in feature_columns:
        if col not in data.columns:
            data[col] = 0

    data = data[feature_columns]

    # ---------------------------------------------
    # SCALE USING TRAINED SCALER
    # ---------------------------------------------
    data_scaled = scaler.transform(data)

    # ---------------------------------------------
    # PREDICT
    # ---------------------------------------------
    probability = model.predict_proba(data_scaled)[0][1]
    prediction = "Yes" if probability > 0.53 else "No"

    # Retention Message -----------------------------------------------------------------------------
    # Generate LLM message if churn predicted

    retention_message = ""
    if prediction == "Yes":
        retention_message = generate_retention_message(
            tenure, Contract, MonthlyCharges
        )

    return f"""
    <html>
    <head>
        <title>Prediction Result</title>
        <style>
            body {{
                font-family: Calibri, 'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #012a4a, #468faf);
                margin: 0;
                padding: 0;
                display: flex;
                justify-content: center;
                align-items: center;
                height: 100vh;
            }}

            .result-card {{
                background: white;
                padding: 40px;
                border-radius: 20px;
                box-shadow: 0 15px 40px rgba(0,0,0,0.3);
                text-align: center;
                width: 400px;
            }}

            h2 {{
                color: #012a4a;
                margin-bottom: 20px;
            }}

            .prediction {{
                font-size: 24px;
                font-weight: bold;
                margin-bottom: 15px;
                color: {"#d00000" if prediction == "Yes" else "#2b9348"};
            }}

            .probability {{
                font-size: 18px;
                margin-bottom: 25px;
                color: #333;
            }}

            .progress-bar {{
                width: 100%;
                background-color: #e0e0e0;
                border-radius: 20px;
                overflow: hidden;
                height: 18px;
                margin-bottom: 25px;
            }}

            .progress {{
                height: 100%;
                width: {probability * 100}%;
                background: linear-gradient(90deg, #2ecc71, #e74c3c);
            }}

            .back-btn {{
                display: inline-block;
                padding: 12px 30px;
                background: #012a4a;
                color: white;
                text-decoration: none;
                border-radius: 10px;
                font-weight: 600;
                transition: 0.3s ease;
            }}

            .back-btn:hover {{
                background: #61a5c2;
                transform: translateY(-2px);
                box-shadow: 0 8px 20px rgba(0,0,0,0.2);
            }}
        </style>
    </head>

    <body>
        <div class="result-card">
            <h2>Prediction Result</h2>

            <div class="prediction">
                Churn: {prediction}
            </div>

            <div class="probability">
                Probability: {probability:.2%}
                {"<h4>Retention Offer</h4><p>" + retention_message + "</p>" if prediction=="Yes" else ""}
            </div>

            <div class="progress-bar">
                <div class="progress"></div>
            </div>

            <a href="/" class="back-btn">Go Back</a>
        </div>
    </body>
    </html>
    """