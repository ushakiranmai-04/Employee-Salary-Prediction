import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Load and Train Model
# -------------------------------
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("employee_data.csv")

    # Clean column names
    df.columns = df.columns.str.strip()

    # Convert 'sex' → 'gender' (IMPORTANT FIX)
    df.rename(columns={'sex': 'gender'}, inplace=True)

    # Select only required columns
    df = df[['age', 'workclass', 'education', 'marital-status',
             'occupation', 'race', 'gender', 'hours-per-week', 'income']]

    # Handle missing values
    df.replace(' ?', pd.NA, inplace=True)
    df.dropna(inplace=True)

    # Encode categorical columns
    label_encoders = {}
    for col in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Split data
    X = df.drop('income', axis=1)
    y = df['income']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    return model, label_encoders, X.columns


# Load model
model, label_encoders, feature_columns = load_and_train_model()

# -------------------------------
# UI
# -------------------------------
st.title("💼 Employee Salary Prediction")
st.write("Predict whether salary is >50K or <=50K")

# User Inputs
age = st.number_input("Age", 18, 100, 30)
workclass = st.selectbox("Workclass", label_encoders['workclass'].classes_)
education = st.selectbox("Education", label_encoders['education'].classes_)
marital_status = st.selectbox("Marital Status", label_encoders['marital-status'].classes_)
occupation = st.selectbox("Occupation", label_encoders['occupation'].classes_)
race = st.selectbox("Race", label_encoders['race'].classes_)
gender = st.selectbox("Gender", label_encoders['gender'].classes_)
hours_per_week = st.slider("Hours Per Week", 1, 100, 40)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Salary"):

    # Create empty input with correct columns
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0

    # Fill values
    input_df['age'] = age
    input_df['workclass'] = label_encoders['workclass'].transform([workclass])[0]
    input_df['education'] = label_encoders['education'].transform([education])[0]
    input_df['marital-status'] = label_encoders['marital-status'].transform([marital_status])[0]
    input_df['occupation'] = label_encoders['occupation'].transform([occupation])[0]
    input_df['race'] = label_encoders['race'].transform([race])[0]
    input_df['gender'] = label_encoders['gender'].transform([gender])[0]
    input_df['hours-per-week'] = hours_per_week

    # Predict
    prediction = model.predict(input_df)[0]

    # Decode result
    result = label_encoders['income'].inverse_transform([prediction])[0]

    # Show output
    st.success(f"Predicted Salary: {result}")