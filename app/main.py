from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.model import DEVICE, load_model, predict_bone_age


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
TEMPLATE_DIR = PROJECT_DIR / "template"
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained model once when the API starts.
    app.state.model = load_model()
    yield
    app.state.model = None


app = FastAPI(
    title="BoneAge AI API",
    description="Research bone-age prediction from hand/wrist X-rays",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/logo.svg")
def get_logo():
    return FileResponse(TEMPLATE_DIR / "logo.svg", media_type="image/svg+xml")

@app.get("/")
def home():
    index_file = TEMPLATE_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Frontend file not found: {index_file}",
        )
    return FileResponse(index_file)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "model", None) is not None,
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    gender: str = Form(...),
):
    if gender.strip().lower() not in ("male", "female", "m", "f"):
        raise HTTPException(
            status_code=422,
            detail="Gender must be Male or Female.",
        )

    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(
            status_code=415,
            detail="Upload a PNG or JPEG image.",
        )

    try:
        image_bytes = await image.read(MAX_IMAGE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image must be 10 MB or smaller.",
            )

        model = getattr(app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded.")

        months, years = predict_bone_age(image_bytes, gender, model)

        return {
            "bone_age_months": round(months, 2),
            "bone_age_years": round(years, 3),
            "device": str(DEVICE),
            "message": "Research estimate only; not a clinical diagnosis.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await image.close()
