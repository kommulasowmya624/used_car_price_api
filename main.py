from fastapi import FastAPI, Form, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import joblib
import numpy as np

app = FastAPI()

templates = Jinja2Templates(directory="templates")

model = joblib.load("model.pkl")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": None}
    )

@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    Year: int = Form(...),
    Present_Price: float = Form(...),
    Driven_kms: int = Form(...),
    Fuel_Type: int = Form(...),
    Selling_type: int = Form(...),
    Transmission: int = Form(...),
    Owner: int = Form(...)
):
    data = np.array([[Year, Present_Price, Driven_kms, Fuel_Type, Selling_type, Transmission, Owner]])
    prediction = model.predict(data)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": round(prediction[0], 2)}
    )