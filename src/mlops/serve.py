import hmac
import io
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, cast

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

logger = logging.getLogger("mlops.serve")

DEFAULT_MODEL_PATH = "models/model.onnx"
DEFAULT_APP_ENV = "local"
DEFAULT_LOG_LEVEL = "INFO"

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    model_loaded: bool
    model_path: str
    app_env: str
    auth_enabled: bool


class PredictRequest(BaseModel):
    """JSON inference request containing image tensor(s)."""

    inputs: list[Any] = Field(
        ...,
        description=(
            "MNIST image tensor(s) as nested lists: (28, 28), (784,), "
            "(1, 28, 28), (batch, 28, 28), (batch, 784), or (batch, 1, 28, 28)."
        ),
    )


class PredictResponse(BaseModel):
    """Inference response containing predicted classes, probabilities, and logits."""

    predictions: list[int]
    probabilities: list[list[float]]
    logits: list[list[float]]


def get_model_path() -> Path:
    """Return configured ONNX model path from MODEL_PATH environment variable."""
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def get_api_key() -> str | None:
    """Return optional API key from API_KEY environment variable."""
    raw = os.environ.get("API_KEY", "").strip()
    return raw or None


def get_app_env() -> str:
    """Return deployment environment name from APP_ENV environment variable."""
    return os.environ.get("APP_ENV", DEFAULT_APP_ENV)


def get_log_level() -> str:
    """Return logging level name from LOG_LEVEL environment variable."""
    return os.environ.get("LOG_LEVEL", DEFAULT_LOG_LEVEL).upper()


def _load_onnx_session(model_path: Path) -> ort.InferenceSession:
    """Load ONNX model into an ONNX Runtime CPU inference session."""
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {model_path}")
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    logger.info("Loaded ONNX model from %s", model_path)
    return session


def _expected_channels(session: ort.InferenceSession) -> int:
    """Infer expected input channel count from the ONNX model input shape."""
    input_shape = session.get_inputs()[0].shape
    if len(input_shape) >= 2 and isinstance(input_shape[1], int):
        return input_shape[1]
    return 1


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities along class dimension."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return cast(np.ndarray, exp_vals / np.sum(exp_vals, axis=1, keepdims=True))


def _prepare_json_inputs(raw: list[Any], expected_channels: int = 1) -> np.ndarray:
    """Validate and reshape JSON input arrays into (batch, channels, 28, 28) float32."""
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid numeric input array: {exc}"
        ) from exc

    if arr.size == 0:
        raise HTTPException(status_code=422, detail="Input array must not be empty")

    if expected_channels == 1:
        if arr.shape == (784,) or arr.shape == (28, 28):
            reshaped = arr.reshape(1, 1, 28, 28)
        elif (arr.ndim == 2 and arr.shape[1] == 784) or (
            arr.ndim == 3 and arr.shape[1:] == (28, 28)
        ):
            reshaped = arr.reshape(arr.shape[0], 1, 28, 28)
        elif arr.ndim == 4 and arr.shape[1:] == (1, 28, 28):
            reshaped = arr
        else:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported input shape {arr.shape}. Expected (28, 28), "
                    "(784,), (B, 28, 28), (B, 784), or (B, 1, 28, 28)."
                ),
            )
    else:
        if arr.ndim == 3 and arr.shape == (expected_channels, 28, 28):
            reshaped = arr.reshape(1, expected_channels, 28, 28)
        elif arr.ndim == 4 and arr.shape[1:] == (expected_channels, 28, 28):
            reshaped = arr
        else:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported input shape {arr.shape}. Expected "
                    f"({expected_channels}, 28, 28) or (B, {expected_channels}, 28, 28)."
                ),
            )

    if not np.isfinite(reshaped).all():
        raise HTTPException(
            status_code=422, detail="Inputs must contain only finite values"
        )

    return np.ascontiguousarray(reshaped, dtype=np.float32)


def _prepare_image_bytes(data: bytes, expected_channels: int = 1) -> np.ndarray:
    """Decode an uploaded image file and preprocess it to (1, channels, 28, 28) float32."""
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")

    try:
        with Image.open(io.BytesIO(data)) as img:
            mode = "L" if expected_channels == 1 else "RGB"
            converted = img.convert(mode).resize(
                (28, 28), Image.Resampling.BILINEAR
            )
            arr = np.asarray(converted, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid image file: {exc}"
        ) from exc

    if expected_channels == 1:
        tensor = arr.reshape(1, 1, 28, 28)
    else:
        tensor = np.transpose(arr, (2, 0, 1)).reshape(1, expected_channels, 28, 28)

    return np.ascontiguousarray(tensor, dtype=np.float32)


def _run_inference(
    session: ort.InferenceSession, batch: np.ndarray
) -> PredictResponse:
    """Run ONNX Runtime inference on a preprocessed batch and format predictions."""
    input_name = session.get_inputs()[0].name
    raw_output = session.run(None, {input_name: batch})[0]
    logits = np.asarray(raw_output, dtype=np.float32)
    probs = _softmax(logits)
    predictions = [int(idx) for idx in np.argmax(logits, axis=1)]
    return PredictResponse(
        predictions=predictions,
        probabilities=cast(list[list[float]], probs.tolist()),
        logits=cast(list[list[float]], logits.tolist()),
    )


def _ensure_session(app: FastAPI) -> ort.InferenceSession | None:
    """Return cached ONNX session or attempt lazy loading if the model file exists."""
    session = cast(ort.InferenceSession | None, getattr(app.state, "session", None))
    if session is not None:
        return session

    model_path = cast(Path, app.state.model_path)
    if model_path.exists():
        session = _load_onnx_session(model_path)
        app.state.session = session
        return session
    return None


def _require_session(request: Request) -> ort.InferenceSession:
    """Return an active ONNX session or raise 503 if the model is unavailable."""
    session = _ensure_session(request.app)
    if session is None:
        model_path = cast(Path, request.app.state.model_path)
        raise HTTPException(
            status_code=503,
            detail=f"Model is not available at {model_path}",
        )
    return session


def _verify_api_key(
    request: Request,
    provided_key: Annotated[str | None, Depends(api_key_header)] = None,
) -> None:
    """Enforce X-API-Key header check when API_KEY is configured."""
    expected_key = cast(str | None, getattr(request.app.state, "api_key", None))
    if expected_key is None:
        return
    if not provided_key or not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def create_app(
    model_path: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application for ONNX model serving."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log_level = getattr(logging, get_log_level(), logging.INFO)
        logger.setLevel(log_level)

        resolved_path = (
            Path(model_path) if model_path is not None else get_model_path()
        )
        resolved_api_key = (
            (api_key.strip() or None) if api_key is not None else get_api_key()
        )
        app.state.model_path = resolved_path
        app.state.api_key = resolved_api_key
        app.state.app_env = get_app_env()
        app.state.session = None
        if resolved_path.exists():
            app.state.session = _load_onnx_session(resolved_path)
        else:
            logger.warning(
                "ONNX model not found at %s during startup; waiting for model file.",
                resolved_path,
            )
        yield
        app.state.session = None

    application = FastAPI(
        title="MNIST ONNX Serve API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> JSONResponse:
        session = _ensure_session(request.app)
        current_path = str(cast(Path, request.app.state.model_path))
        loaded = session is not None
        payload = HealthResponse(
            status="ok" if loaded else "unavailable",
            model_loaded=loaded,
            model_path=current_path,
            app_env=cast(str, getattr(request.app.state, "app_env", DEFAULT_APP_ENV)),
            auth_enabled=getattr(request.app.state, "api_key", None) is not None,
        )
        status_code = 200 if loaded else 503
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    @application.post(
        "/predict",
        response_model=PredictResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    def predict_json(payload: PredictRequest, request: Request) -> PredictResponse:
        session = _require_session(request)
        channels = _expected_channels(session)
        batch = _prepare_json_inputs(payload.inputs, expected_channels=channels)
        return _run_inference(session, batch)

    @application.post(
        "/predict/image",
        response_model=PredictResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    async def predict_image(
        request: Request,
        file: Annotated[UploadFile, File()],
    ) -> PredictResponse:
        session = _require_session(request)
        channels = _expected_channels(session)
        contents = await file.read()
        batch = _prepare_image_bytes(contents, expected_channels=channels)
        return _run_inference(session, batch)

    return application


app = create_app()
