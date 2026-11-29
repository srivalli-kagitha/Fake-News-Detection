"""Batch processing: a CSV of news texts, or a ZIP / several image files."""
import io
import uuid
import zipfile
from collections import Counter
from pathlib import PurePosixPath

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..config import get_settings
from ..database import save_check
from ..services.claim_verifier import verify_text
from ..services.image_detector import get_image_detector
from ..services.language import resolve_language
from ..services.text_classifier import get_text_classifier
from .image import MAX_IMAGE_BYTES, read_image

router = APIRouter(tags=["batch"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_CSV_BYTES = 50 * 1024 * 1024
MAX_ZIP_BYTES = 500 * 1024 * 1024  # the upload itself
MAX_UNZIPPED_BYTES = 1024 * 1024 * 1024  # all images inside, after decompression


def _read_upload(upload: UploadFile, limit: int, what: str) -> bytes:
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"{upload.filename or what} is larger than {limit // (1024 * 1024)} MB.")
    return data


def _safe_cell(value):
    """Text from uploads goes into a CSV people open in Excel: stop cells being run as formulas."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value
TEXT_COLUMN_NAMES = ("text", "news", "content", "article", "title", "headline")


def _read_csv(data: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise HTTPException(400, f"Could not read CSV: {exc}")
    raise HTTPException(400, "Could not decode the CSV file. Save it as UTF-8.")


def _save_output(df: pd.DataFrame, prefix: str) -> str:
    job_id = f"{prefix}_{uuid.uuid4().hex[:10]}"
    df = df.map(_safe_cell) if hasattr(df, "map") else df.applymap(_safe_cell)
    df.to_csv(get_settings().outputs_dir / f"{job_id}.csv", index=False, encoding="utf-8-sig")
    return job_id


@router.post("/batch/text")
def batch_text(file: UploadFile = File(...), language: str = Form("auto"), verify_claims: bool = Form(False)):
    settings = get_settings()
    df = _read_csv(_read_upload(file, MAX_CSV_BYTES, "CSV file"))
    column = next((c for c in df.columns if str(c).strip().lower() in TEXT_COLUMN_NAMES), None)
    if column is None:
        raise HTTPException(400, f"CSV needs a column named one of: {', '.join(TEXT_COLUMN_NAMES)}.")

    df = df[df[column].notna()].head(settings.max_batch_rows).reset_index(drop=True)
    texts = df[column].astype(str).tolist()
    if not texts:
        raise HTTPException(400, "The CSV has no text rows.")
    if "language" in df.columns:
        languages = [resolve_language(t, str(l)) for t, l in zip(texts, df["language"])]
    else:
        languages = [resolve_language(t, language) for t in texts]

    predictions: list[dict | None] = [None] * len(texts)
    for lang in sorted(set(languages)):
        idx = [i for i, l in enumerate(languages) if l == lang]
        outputs = get_text_classifier(lang).predict_many([texts[i] for i in idx])
        for i, out in zip(idx, outputs):
            predictions[i] = out

    rows = []
    for i, (text, lang, pred) in enumerate(zip(texts, languages, predictions)):
        row = {
            "row": i + 1,
            "text": text,
            "language": lang,
            "prediction": pred["label"],
            "confidence": round(pred["confidence"], 4),
            "fake_probability": round(pred["fake_probability"], 4),
        }
        if verify_claims:
            summary = verify_text(text, lang)["summary"]
            row["claim_verdict"] = summary["verdict"]
            row["credibility_score"] = summary["credibility_score"]
        rows.append(row)

    out = pd.DataFrame(rows)
    job_id = _save_output(out, "text")
    counts = dict(Counter(out["prediction"]))
    save_check(
        kind="batch_text",
        input_preview=f"{file.filename} ({len(rows)} rows)",
        verdict=", ".join(f"{k}: {v}" for k, v in counts.items()),
        details={"job_id": job_id, "counts": counts,
                 "result": {"job_id": job_id, "total": len(rows), "counts": counts, "results": rows[:2000]}},
    )
    return {"job_id": job_id, "total": len(rows), "counts": counts, "results": rows}


@router.post("/batch/images")
def batch_images(files: list[UploadFile] = File(...)):
    settings = get_settings()
    images: list[tuple[str, bytes | str]] = []  # (name, image bytes, or why it was skipped)
    unzipped = 0
    for upload in files:
        if len(images) >= settings.max_batch_rows:
            break
        name = upload.filename or "upload"
        if name.lower().endswith(".zip"):
            data = _read_upload(upload, MAX_ZIP_BYTES, "ZIP file")
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for info in zf.infolist():
                        if len(images) >= settings.max_batch_rows:
                            break
                        path = PurePosixPath(info.filename)
                        if (
                            info.is_dir()
                            or path.suffix.lower() not in IMAGE_EXTENSIONS
                            or path.name.startswith(".")
                            or "__MACOSX" in path.parts
                        ):
                            continue
                        # Sizes are checked before decompressing, so a small "ZIP bomb" cannot fill the memory.
                        if info.file_size > MAX_IMAGE_BYTES:
                            images.append((info.filename, "larger than 15 MB"))
                            continue
                        # The header size can lie, so the real bytes are read with a cap and counted too.
                        with zf.open(info) as entry:
                            content = entry.read(MAX_IMAGE_BYTES + 1)
                        if len(content) > MAX_IMAGE_BYTES:
                            images.append((info.filename, "larger than 15 MB"))
                            continue
                        unzipped += len(content)
                        if unzipped > MAX_UNZIPPED_BYTES:
                            raise HTTPException(413, f"The images in {name} add up to more than 1 GB.")
                        images.append((info.filename, content))
            except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError):
                raise HTTPException(400, f"{name} is not a valid ZIP file.")
        else:
            data = upload.file.read(MAX_IMAGE_BYTES + 1)
            images.append((name, data if len(data) <= MAX_IMAGE_BYTES else "larger than 15 MB"))

    if not images:
        raise HTTPException(400, "No images found. Upload .jpg/.png/.webp files or a ZIP containing them.")

    detector = get_image_detector()
    rows = []
    for i, (name, data) in enumerate(images):
        try:
            if isinstance(data, str):
                raise HTTPException(413, f"{name} is {data}.")
            pred = detector.predict(read_image(data, name))
            rows.append(
                {
                    "row": i + 1,
                    "filename": name,
                    "prediction": pred["label"],
                    "confidence": round(pred["confidence"], 4),
                    "fake_probability": round(pred["fake_probability"], 4),
                }
            )
        except Exception as exc:  # one bad file must not throw away the results of the others
            detail = exc.detail if isinstance(exc, HTTPException) else f"could not be checked ({type(exc).__name__})"
            rows.append({"row": i + 1, "filename": name, "prediction": "Error", "confidence": None,
                         "fake_probability": None, "error": detail})

    out = pd.DataFrame(rows)
    job_id = _save_output(out, "images")
    counts = dict(Counter(out["prediction"]))
    save_check(
        kind="batch_image",
        input_preview=f"{len(rows)} images",
        verdict=", ".join(f"{k}: {v}" for k, v in counts.items()),
        details={"job_id": job_id, "counts": counts,
                 "result": {"job_id": job_id, "total": len(rows), "counts": counts, "results": rows[:2000]}},
    )
    return {"job_id": job_id, "total": len(rows), "counts": counts, "results": rows}


@router.get("/batch/{job_id}/download")
def download(job_id: str):
    if not job_id.replace("_", "").isalnum():
        raise HTTPException(400, "Invalid job id.")
    path = get_settings().outputs_dir / f"{job_id}.csv"
    if not path.exists():
        raise HTTPException(404, "Result file not found.")
    return FileResponse(path, media_type="text/csv", filename=f"truthlens_{job_id}.csv")
