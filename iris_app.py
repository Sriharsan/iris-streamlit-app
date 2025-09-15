import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names


# Create pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=200))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# Streamlit App UI
st.title("🌸 Iris Flower Prediction App")
st.write("A simple Streamlit app using Logistic Regression on the Iris dataset.")

st.sidebar.header("Input Features")

# User input sliders
sepal_length = st.sidebar.slider("Sepal Length (cm)", float(X[:,0].min()), float(X[:,0].max()), float(X[:,0].mean()))
sepal_width = st.sidebar.slider("Sepal Width (cm)", float(X[:,1].min()), float(X[:,1].max()), float(X[:,1].mean()))
petal_length = st.sidebar.slider("Petal Length (cm)", float(X[:,2].min()), float(X[:,2].max()), float(X[:,2].mean()))
petal_width = st.sidebar.slider("Petal Width (cm)", float(X[:,3].min()), float(X[:,3].max()), float(X[:,3].mean()))

# Convert input to array
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Prediction
prediction = pipeline.predict(input_data)[0]
prediction_proba = pipeline.predict_proba(input_data)[0]

# Display results
st.subheader("Prediction")
st.write(f"**Predicted Species:** {class_names[prediction].capitalize()}")

st.subheader("Prediction Probabilities")
proba_df = pd.DataFrame([prediction_proba], columns=class_names)
st.bar_chart(proba_df.T)

st.write(f"📊 Model Test Accuracy: **{acc:.2f}**")
