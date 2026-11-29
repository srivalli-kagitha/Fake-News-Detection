"""TruthLens AI - FastAPI application.

Run:  uvicorn app.main:app --port 8000      (from the backend folder)
Docs: http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import get_settings
from .database import init_db
from .routers import batch, image, system, text
from .services.common import ModelNotReadyError
from .services.warmup import start_warmup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("truthlens")
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    start_warmup()
    logger.info("TruthLens AI backend started. Models are loading in the background.")
    yield


app = FastAPI(
    title="TruthLens AI API",
    description="Explainable multilingual multimodal fake news and AI-generated image detection.",
    version="1.0.0",
    lifespan=lifespan,
)

# Unexpected errors are turned into a JSON 500 here, inside the CORS middleware added below, so the
# browser can read the response (an app-level Exception handler runs outside CORS and shows "Network Error").
@app.middleware("http")
async def unexpected_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Something went wrong on the server. The backend window shows the details."})


app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ModelNotReadyError)
async def model_not_ready_handler(_: Request, exc: ModelNotReadyError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


for router in (system.router, text.router, image.router, batch.router):
    app.include_router(router, prefix="/api")


@app.get("/")
def root():
    return {"message": "TruthLens AI API is running. Open /docs for the API documentation."}
