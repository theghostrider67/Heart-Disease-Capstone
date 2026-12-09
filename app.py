import gradio as gr
import joblib
import pandas as pd

model = joblib.load("heart_model.pkl")

featureColumns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def predictHeartDisease(
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal,
):
    inputData = pd.DataFrame(
        [
            [
                age,
                sex,
                cp,
                trestbps,
                chol,
                fbs,
                restecg,
                thalach,
                exang,
                oldpeak,
                slope,
                ca,
                thal,
            ]
        ],
        columns=featureColumns,
    )

    prediction = int(model.predict(inputData)[0])
    probabilities = model.predict_proba(inputData)[0]

    riskProbability = round(float(probabilities[1]) * 100, 2)
    healthyProbability = round(float(probabilities[0]) * 100, 2)

    if prediction == 1:
        status = f"High Risk of Heart Disease ({riskProbability}% probability)"
    else:
        status = f"Low Risk of Heart Disease ({healthyProbability}% probability)"

    return {
        "Diagnosis": status,
        "Heart Disease Probability (%)": riskProbability,
        "No Heart Disease Probability (%)": healthyProbability,
    }


interface = gr.Interface(
    fn=predictHeartDisease,
    inputs=[
        gr.Number(label="Age (years)", value=55, precision=0),
        gr.Radio(choices=[("Female", 0), ("Male", 1)], label="Sex", value=1),
        gr.Dropdown(
            choices=[
                ("Typical Angina (0)", 0),
                ("Atypical Angina (1)", 1),
                ("Non-anginal Pain (2)", 2),
                ("Asymptomatic (3)", 3),
            ],
            label="Chest Pain Type (cp)",
            value=0,
        ),
        gr.Number(label="Resting Blood Pressure (trestbps in mm Hg)", value=130),
        gr.Number(label="Serum Cholesterol (chol in mg/dl)", value=240),
        gr.Radio(
            choices=[("False (<= 120 mg/dl)", 0), ("True (> 120 mg/dl)", 1)],
            label="Fasting Blood Sugar > 120 mg/dl (fbs)",
            value=0,
        ),
        gr.Dropdown(
            choices=[
                ("Normal (0)", 0),
                ("ST-T Wave Abnormality (1)", 1),
                ("Left Ventricular Hypertrophy (2)", 2),
            ],
            label="Resting ECG Results (restecg)",
            value=0,
        ),
        gr.Number(label="Max Heart Rate Achieved (thalach)", value=150),
        gr.Radio(
            choices=[("No (0)", 0), ("Yes (1)", 1)],
            label="Exercise Induced Angina (exang)",
            value=0,
        ),
        gr.Number(label="ST Depression Induced by Exercise (oldpeak)", value=1.0),
        gr.Dropdown(
            choices=[
                ("Upsloping (0)", 0),
                ("Flat (1)", 1),
                ("Downsloping (2)", 2),
            ],
            label="Slope of Peak Exercise ST Segment (slope)",
            value=1,
        ),
        gr.Slider(minimum=0, maximum=4, step=1, label="Major Vessels Colored by Fluoroscopy (ca)", value=0),
        gr.Dropdown(
            choices=[
                ("Normal (1)", 1),
                ("Fixed Defect (2)", 2),
                ("Reversible Defect (3)", 3),
            ],
            label="Thalassemia (thal)",
            value=2,
        ),
    ],
    outputs=gr.JSON(label="Prediction Result"),
    title="Heart Disease Risk Prediction System",
    description="Enter the 13 clinical parameters to evaluate heart disease risk using the trained Random Forest model.",
)

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    interface.launch(server_name="0.0.0.0", server_port=port)