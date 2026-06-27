from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd


app = FastAPI()
model = joblib.load("best_model.pkl")


class Property(BaseModel):
    Area: float
    Bedrooms: int
    Bathrooms: int
    Age: int
    Location: str
    Property_Type: str


@app.post("/predict")
def predict_price(property: Property):
    input_data = pd.DataFrame(
        [{
            "Area": property.Area,
            "Bedrooms": property.Bedrooms,
            "Bathrooms": property.Bathrooms,
            "Age": property.Age,
            "Location": property.Location,
            "Property_Type": property.Property_Type,
        }]
    )
    prediction = model.predict(input_data)
    return {"predicted_price": float(prediction[0])}