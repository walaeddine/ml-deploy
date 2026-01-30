from pydantic import BaseModel
from datetime import datetime
from typing import Optional, Dict

class TelemetryInput(BaseModel):
    # vehicleId removed (not needed for single-request inference)
    messageTimestamp: datetime
    odometer: float
    fuelLevel: float
    totalRuntime: float

class PredictionRequest(BaseModel):
    previous: TelemetryInput
    current: TelemetryInput

class PredictionResponse(BaseModel):
    is_anomaly: bool
    confidence: float
    features: Optional[Dict[str, float]] = None
    rule_triggered: Optional[str] = None
