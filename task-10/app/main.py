from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.inference import predict
from app.schema import PredictionResponse, SensorReading

app = FastAPI(
    title="Predictive Maintenance API",
    description="Predicts machine failure type from live sensor readings (Task 9 model, served).",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Pydantic validation failures default to 422; the task spec requires 400
    Bad Request for invalid input (wrong type, malformed payload, etc)."""
    return JSONResponse(
        status_code=400,
        content={"detail": "Invalid input", "errors": exc.errors()},
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_failure(reading: SensorReading):
    return predict(reading)
