# CardioSense AI — Heart Disease Risk Prediction System

An end-to-end machine learning web application that predicts heart disease risk from 13 clinical parameters using a trained Random Forest Classifier.

**Live Demo:** [https://heart-disease-capstone.onrender.com/](https://heart-disease-capstone.onrender.com/)

## Model Overview
- **Algorithm:** Random Forest Classifier (`scikit-learn`)
- **Test Accuracy:** 85.00%
- **Input Features (13):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`
- **Output:** Binary risk classification (`Low Risk` / `High Risk`) with class probability breakdown

## Tech Stack
- **Machine Learning:** Scikit-Learn, Pandas, NumPy, Joblib
- **Frontend / UI:** Gradio
- **Deployment:** Docker on Render

## Run Locally

```bash
git clone [https://github.com/theghostrider67/Heart-Disease-Capstone.git](https://github.com/theghostrider67/Heart-Disease-Capstone.git)
cd Heart-Disease-Capstone
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py