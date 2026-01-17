mport streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# Load data
data = pd.read_excel("cleaned_data.xlsx")


# Preprocess
if 'Loan_ID' in data.columns:
    data.drop(columns=['Loan_ID'], inplace=True)


# Encode categoricals
label_encoders = {}
for column in data.select_dtypes(include='object').columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le


X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']


# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Split and train
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# Streamlit UI
st.title("🏦 Loan Approval Predictor")
st.write("Fill in the details to check if a loan will be approved.")


# Input fields
Gender = st.selectbox("Gender", ["Male", "Female"])
Married = st.selectbox("Married", ["Yes", "No"])
Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
ApplicantIncome = st.number_input("Applicant Income", value=5000)
CoapplicantIncome = st.number_input("Coapplicant Income", value=0)
LoanAmount = st.number_input("Loan Amount", value=100)
Loan_Amount_Term = st.number_input("Loan Term (in days)", value=360)
Credit_History = st.selectbox("Credit History", [1.0, 0.0])
Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
Property_Area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])


# Transform input to match model format
input_dict = {
    'Gender': label_encoders['Gender'].transform([Gender])[0],
    'Married': label_encoders['Married'].transform([Married])[0],
    'Education': label_encoders['Education'].transform([Education])[0],
    'Self_Employed': label_encoders['Self_Employed'].transform([Self_Employed])[0],
    'ApplicantIncome': ApplicantIncome,
    'CoapplicantIncome': CoapplicantIncome,
    'LoanAmount': LoanAmount,
    'Loan_Amount_Term': Loan_Amount_Term,
    'Credit_History': Credit_History,
    'Dependents': label_encoders['Dependents'].transform([Dependents])[0],
    'Property_Area': label_encoders['Property_Area'].transform([Property_Area])[0],
}


input_df = pd.DataFrame([input_dict])[X.columns]
input_scaled = scaler.transform(input_df)


# Prediction
if st.button("Predict Loan Status"):
    result = model.predict(input_scaled)
    st.success("✅ Loan Approved" if result[0] == 1 else "❌ Loan Denied")

