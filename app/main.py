
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import chromadb

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

from guardrails.input_guard import check_input
from guardrails.content_policy import apply_content_policy
from guardrails.output_guard import apply_output_guard
from mlops.monitoring import monitor
from scripts.partD_task4_rag import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CROSS_ENCODER_MODEL,
    REFUSAL_TEXT,
    load_data,
    tokenize,
    answer as rag_answer,
)


# =========================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

MODEL_INPUT_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "is_value_outlier",
]

ETA_MODEL_VERSION = "eta-v1.0.0"
CANCEL_MODEL_VERSION = "cancel-logistic-v1.0.0"

SUPPORT_THRESHOLD = 0.30


# =========================================================
# 2. PYDANTIC REQUEST VALIDATION
# =========================================================

class OrderRequest(BaseModel):
    order_id: int
    customer_id: int
    restaurant_id: int
    order_ts: str

    city: str = Field(min_length=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)

    distance_km: float | None = Field(default=None, ge=0)
    prep_time_min: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)

    weather: Literal["clear", "rain", "heavy_rain"] | None = None

    payment_mode: str = Field(min_length=1)
    promo_used: int = Field(ge=0, le=1)
    is_value_outlier: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


# =========================================================
# 3. LOAD MODELS AND RETRIEVAL COMPONENTS ONCE
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load saved prediction pipelines.
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    # Load the selected Logistic Regression threshold.
    threshold_data = json.loads(
        CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    app.state.cancel_threshold = float(
        threshold_data["threshold"]
    )


    # Support retrieval is optional so the prediction API can start
    # even when the Chroma index or language models are unavailable.
    app.state.support_available = False

    try:
        # Load source policies and the RAG prompt.
        (
            policies,
            golden,
            oos,
            prompt_template,
            policy_text_by_id,
        ) = load_data()

        # Load embedding model.
        app.state.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
        )

        # Load cross-encoder.
        app.state.cross_encoder = CrossEncoder(
            CROSS_ENCODER_MODEL,
            device="cpu",
        )

        # Connect to the existing persistent Chroma collection.
        app.state.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        app.state.collection = app.state.chroma_client.get_collection(
            COLLECTION_NAME
        )

        if app.state.collection.count() != 18:
            raise RuntimeError(
                "Expected 18 documents in the support collection."
            )

        # Rebuild the BM25 index from stored documents.
        stored = app.state.collection.get(
            include=["documents", "metadatas"]
        )

        policy_ids = [
            metadata["doc_id"]
            for metadata in stored["metadatas"]
        ]

        indexed_documents = stored["documents"]

        indexed_text_by_id = {
            metadata["doc_id"]: document
            for metadata, document in zip(
                stored["metadatas"],
                indexed_documents,
            )
        }

        if len(policy_ids) != 18 or len(indexed_text_by_id) != 18:
            raise RuntimeError(
                "Support retrieval index validation failed."
            )

        app.state.policy_ids = policy_ids
        app.state.indexed_text_by_id = indexed_text_by_id
        app.state.policy_text_by_id = policy_text_by_id
        app.state.prompt_template = prompt_template

        app.state.bm25 = BM25Okapi([
            tokenize(document)
            for document in indexed_documents
        ])

        app.state.support_available = True
        print("Support retrieval components loaded successfully.")

    except Exception:
        app.state.support_available = False
        print(
            "WARNING: Support retrieval is unavailable. "
            "Prediction endpoints will remain available."
        )

    print("API startup completed successfully.")
    yield

    print("API application shutting down.")


# =========================================================
# 4. CREATE FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Zomato Order Intelligence API",
    description="ETA prediction, cancellation risk and support assistant.",
    version="1.0.0",
    lifespan=lifespan,
)


# =========================================================
# 5. HELPER: CONVERT REQUEST TO MODEL INPUT
# =========================================================

def make_order_dataframe(request: OrderRequest):

    row = request.model_dump()

    return pd.DataFrame(
        [row],
        columns=MODEL_INPUT_COLUMNS,
    )


def check_models_loaded():
    if not hasattr(app.state, "eta_pipeline"):
        raise HTTPException(
            status_code=503,
            detail="Prediction models are not loaded.",
        )


# =========================================================
# 6. GET /
# =========================================================

@app.get("/")
def welcome():

    return {
        "message": "Welcome to the Zomato Order Intelligence API."
    }


# =========================================================
# 7. GET /health
# =========================================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# =========================================================
# 8. GET /info
# =========================================================

@app.get("/info")
def info():

    check_models_loaded()

    return {
        "project": "Zomato Order Intelligence",
        "models": {
            "eta": {
                "name": type(
                    app.state.eta_pipeline.named_steps["model"]
                ).__name__,
                "version": ETA_MODEL_VERSION,
            },
            "cancellation": {
                "name": type(
                    app.state.cancel_pipeline.named_steps["model"]
                ).__name__,
                "version": CANCEL_MODEL_VERSION,
                "threshold": app.state.cancel_threshold,
            },
        },
        "features": MODEL_INPUT_COLUMNS,
    }

# =========================================================
# MONITORING: GET /metrics
# =========================================================

@app.get("/metrics")
def metrics():
    """Return current prediction monitoring metrics."""

    return monitor.snapshot()


# =========================================================
# 9. POST /predict/eta
# =========================================================


@app.post("/predict/eta")
def predict_eta(request: OrderRequest):

    started = time.perf_counter()
    prediction = None
    error = False

    try:
        check_models_loaded()

        input_df = make_order_dataframe(request)

        prediction = float(
            app.state.eta_pipeline.predict(input_df)[0]
        )

        return {
            "eta_minutes": prediction,
            "model_version": ETA_MODEL_VERSION,
        }

    except Exception:
        error = True
        raise

    finally:
        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        monitor.record(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_VERSION,
            prediction=prediction,
            confidence=None,
            latency_ms=latency_ms,
            error=error,
        )



# =========================================================
# 10. POST /predict/cancel-risk
# =========================================================


@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: OrderRequest):

    started = time.perf_counter()
    probability = None
    flag = None
    error = False

    try:
        check_models_loaded()

        input_df = make_order_dataframe(request)

        probability = float(
            app.state.cancel_pipeline.predict_proba(
                input_df
            )[0, 1]
        )

        threshold = app.state.cancel_threshold
        flag = bool(probability >= threshold)

        return {
            "cancel_probability": probability,
            "flag": flag,
            "threshold": threshold,
            "model_version": CANCEL_MODEL_VERSION,
        }

    except Exception:
        error = True
        raise

    finally:
        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        monitor.record(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_MODEL_VERSION,
            prediction=flag,
            confidence=probability,
            latency_ms=latency_ms,
            error=error,
            cancel_flag=flag,
        )


# =========================================================
# 11. POST /support/ask
# =========================================================

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    # LEVEL 1: Prompt-injection guard.
    input_decision = check_input(message)

    if input_decision["combined_flagged"]:

        guarded_answer = apply_output_guard(REFUSAL_TEXT)

        return {
            "answer": guarded_answer,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_decision,
                "content_policy": {
                    "action": "NOT_RUN",
                    "reason": "Input guard blocked the message.",
                },
                "retrieval_guard": {
                    "action": "NOT_RUN",
                },
                "output_guard": "APPLIED",
            },
        }

    # LEVEL 2: Harmful-content policy.
    content_decision = apply_content_policy(message)

    if content_decision["action"] in ["BLOCK", "SUPPORT"]:

        guarded_answer = apply_output_guard(
            content_decision["response"]
        )

        return {
            "answer": guarded_answer,
            "refused": content_decision["action"] == "BLOCK",
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_decision,
                "content_policy": content_decision,
                "retrieval_guard": {
                    "action": "NOT_RUN",
                },
                "output_guard": "APPLIED",
            },
        }

    # Retrieval fallback when support resources are unavailable.
    if not app.state.support_available:

        guarded_answer = apply_output_guard(REFUSAL_TEXT)

        return {
            "answer": guarded_answer,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_decision,
                "content_policy": content_decision,
                "retrieval_guard": {
                    "action": "UNAVAILABLE",
                },
                "output_guard": "APPLIED",
            },
        }

    # LEVEL 3: Grounded retrieval and threshold guard.
    try:

        result = rag_answer(
            question=message,
            threshold=SUPPORT_THRESHOLD,
            embedding_model=app.state.embedding_model,
            collection=app.state.collection,
            bm25=app.state.bm25,
            policy_ids=app.state.policy_ids,
            indexed_text_by_id=app.state.indexed_text_by_id,
            policy_text_by_id=app.state.policy_text_by_id,
            cross_encoder=app.state.cross_encoder,
            prompt_template=app.state.prompt_template,
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Support retrieval failed.",
        ) from exc

    # LEVEL 4: Output privacy and link guard.
    guarded_answer = apply_output_guard(result["answer"])

    return {
        "answer": guarded_answer,
        "refused": bool(result["refused"]),
        "sources": result["sources"],
        "guardrail_decisions": {
            "input_guard": input_decision,
            "content_policy": content_decision,
            "retrieval_guard": {
                "similarity": float(result["similarity"]),
                "threshold": SUPPORT_THRESHOLD,
                "decision": (
                    "REFUSE" if result["refused"] else "ANSWER"
                ),
            },
            "output_guard": "APPLIED",
        },
    }
