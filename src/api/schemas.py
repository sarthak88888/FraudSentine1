"""
src/api/schemas.py
-------------------
Pydantic v2 request/response models for the FraudSentinel REST API.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., example="txn_abc123")
    features: Dict[str, float] = Field(
        ...,
        description="V1-V28 (PCA features) + Amount",
        example={
            "V1": -1.3598, "V2": -0.0727, "V3": 2.5363,
            "V4":  1.3781, "V5": -0.3383, "V6":  0.4623,
            "V7":  0.2396, "V8":  0.0986, "V9":  0.3637,
            "V10": 0.0907, "V11":-0.5515, "V12":-0.6178,
            "V13":-0.9913, "V14":-0.3111, "V15": 1.4681,
            "V16":-0.4703, "V17": 0.2079, "V18": 0.0257,
            "V19": 0.4039, "V20": 0.2514, "V21":-0.0183,
            "V22": 0.2778, "V23":-0.1104, "V24": 0.0669,
            "V25": 0.1285, "V26":-0.1891, "V27": 0.1335,
            "V28":-0.0210, "Amount": 149.62,
        },
    )


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest] = Field(
        ..., max_length=1000, description="Max 1,000 transactions per batch"
    )


# ── Responses ─────────────────────────────────────────────────────────────────

class SHAPExplanation(BaseModel):
    base_value:        float
    top_features:      Dict[str, float]
    all_contributions: Optional[Dict[str, float]] = None


class PredictionResponse(BaseModel):
    transaction_id:    str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud:          bool
    risk_level:        str   = Field(..., pattern="^(HIGH|MEDIUM|LOW)$")
    explanation:       Optional[SHAPExplanation] = None
    model_version:     Optional[int] = None        # which model version produced this score


class BatchPredictionItem(BaseModel):
    transaction_id:    str
    fraud_probability: float
    is_fraud:          bool
    risk_level:        str


class BatchPredictionResponse(BaseModel):
    total:          int
    fraud_detected: int
    results:        List[BatchPredictionItem]
    model_version:  Optional[int] = None


class HealthResponse(BaseModel):
    status:  str
    service: str
    version: str
    model_loaded: bool
    model_version: Optional[int] = None


class DriftReportResponse(BaseModel):
    timestamp:        str
    drift_detected:   bool
    drift_score:      float
    drifted_features: List[str]
    n_reference:      int
    n_current:        int
