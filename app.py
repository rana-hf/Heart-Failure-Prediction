# ==============================
# Heart Failure Prediction App
# Random Forest + Feature Selection
# ==============================

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==============================
# page title

st.title("Heart Failure Prediction")

st.write("Predict heart disease risk using Machine Learning")

# ==============================
# load data

df = pd.read_csv(r"I:\الفرقة التالتة\الترم التاني\Machine learning\Heart failure prediction\heart.csv")

df = pd.get_dummies(df, columns=['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope'])


X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# ==============================

X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==============================
# scaling

scaler = MinMaxScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# ==============================
# feature selection

selector = SelectKBest(chi2, k=8)

x_train_selected = selector.fit_transform(
    x_train_scaled,
    y_train
)

x_test_selected = selector.transform(
    x_test_scaled
)

# ==============================
# model

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

model.fit(x_train_selected, y_train)

# ==============================
# accuracy

y_pred = model.predict(x_test_selected)

acc = accuracy_score(y_test, y_pred)

st.sidebar.success(f"Accuracy: {acc:.2f}")

# ==============================
# user inputs


col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 100, 50)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
    resting_bp = st.slider("Resting Blood Pressure", 80, 200, 120)
    cholesterol = st.slider("Cholesterol", 100, 600, 200)

with col2:
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)
    exercise_angina = st.selectbox("Exercise Induced Angina", ["Y", "N"])
    oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# ==============================
#convert the input


user_data = {
    'Age': [age],
    'Sex': [sex],
    'ChestPainType': [chest_pain],
    'RestingBP': [resting_bp],
    'Cholesterol': [cholesterol],
    'FastingBS': [fasting_bs],
    'RestingECG': [resting_ecg],
    'MaxHR': [max_hr],
    'ExerciseAngina': [exercise_angina],
    'Oldpeak': [oldpeak],
    'ST_Slope': [st_slope]
}

input_df = pd.DataFrame(user_data)
input_df_encoded = pd.get_dummies(input_df)
input_df_encoded = input_df_encoded.reindex(columns=X.columns, fill_value=0)

# scaling and selection
# ==============================

input_scaled = scaler.transform(input_df_encoded)
input_selected = selector.transform(input_scaled)

# PREDICTION
# ==============================

if st.button("Predict"):
    prediction = model.predict(input_selected)
    
    st.subheader("Result:")
    if prediction[0] == 1:
        st.error("⚠️ Warning: High Risk of Heart Disease Detected")
    else:
        st.success("✅ Good News: Low Risk of Heart Disease")