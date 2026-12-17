
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import pandas as pd

# Create Application
app = FastAPI(title="Employee Salary Estimator")

# Load Model
with open("polynomial_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
poly = saved_data["poly"]


# Input Schema
class Employee(BaseModel):
    experience: float = Field(ge=0, le=50)


# Home API
@app.get("/")
def home():
    return {
        "message": "Welcome to Salary Prediction API"
    }


# Health API
@app.get("/health")
def health():
    return {
        "status": "API is running"
    }


# Prediction API
@app.post("/estimate-salary")
def predict_salary(employee: Employee):

    input_data = pd.DataFrame(
        [[employee.experience]],
        columns=["YearsExperience"]
    )

    transformed_data = poly.transform(input_data)

    prediction = model.predict(transformed_data)

    return {
        "experience": employee.experience,
        "predicted_salary": round(float(prediction[0]), 2),
        "status": "Success"
    }
