"""Data preparation helpers for the educational demonstration dataset."""
import pandas as pd

FEATURES = [
    "Age", "Gender", "Fever", "Cough", "Headache", "Fatigue",
    "Sore_Throat", "Sneezing", "Nausea", "Body_Pain",
    "Blood_Pressure", "Sugar_Level", "Cholesterol"
]
TARGET = "Disease"

def load_dataset(path="dataset/disease_dataset.csv"):
    df = pd.read_csv(path)
    df = df.drop_duplicates().dropna(subset=FEATURES + [TARGET])
    return df
