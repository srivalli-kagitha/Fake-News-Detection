import base64
import io
import ipaddress
import socket
from pathlib import PurePosixPath
from urllib.parse import unquote, urljoin, urlparse

import requests
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from ..database import save_check
from ..services.image_detector import get_image_detector

router = APIRouter(tags=["image"])

MAX_IMAGE_BYTES = 15 * 1024 * 1024


def read_image(data: bytes, name: str = "image") -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"{name} is larger than 15 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image
    except Image.DecompressionBombError:
        raise HTTPException(413, f"{name} has too many pixels.")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, f"{name} is not a valid image file.")


def thumbnail(image: Image.Image, size: int = 480) -> str:
    """A small JPEG of the checked image, so the report can show it again from History."""
    small = image.convert("RGB")
    small.thumbnail((size, size))
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def check_image(image: Image.Image, name: str, explain: bool) -> dict:
    detector = get_image_detector()
    result = detector.predict_with_gradcam(image) if explain else detector.predict(image)
    result["filename"] = name
    result["thumbnail"] = thumbnail(image)
    result["id"] = save_check(
        kind="image",
        input_preview=name,
        verdict=result["label"],
        confidence=result["confidence"],
        details={"probabilities": result["probabilities"], "result": dict(result)},
    )
    return result


@router.post("/image/analyze")
def analyze_image(file: UploadFile = File(...), explain: bool = Form(True)):
    # Plain `def` so FastAPI runs the heavy model work in a worker thread.
    name = file.filename or "image"
    return check_image(read_image(file.file.read(MAX_IMAGE_BYTES + 1), name), name, explain)


class ImageUrlRequest(BaseModel):
    url: str
    explain: bool = True


def _public_host(host: str, port: int) -> bool:
    """True only if every address the host resolves to is on the public internet (no localhost/LAN)."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError):
        return False
    return bool(infos) and all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos)


def _connected_to_public(resp) -> bool:
    """True if the open connection behind a streamed response goes to a public address."""
    try:
        sock = resp.raw._connection.sock
        ip = sock.getpeername()[0]
    except (AttributeError, OSError, IndexError, TypeError):
        return False  # can't tell where it went: refuse rather than guess
    return ipaddress.ip_address(ip.split("%")[0]).is_global


def fetch_image_url(url: str) -> bytes:
    """Download an image that was pasted from a web page, at most 15 MB, public hosts only."""
    for _ in range(4):  # the request plus up to 3 redirects, each one checked again
        parts = urlparse(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise HTTPException(400, "Only http and https image links can be checked.")
        if not _public_host(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)):
            raise HTTPException(400, "That image link does not point to a public website.")
        try:
            resp = requests.get(url, stream=True, timeout=10, allow_redirects=False,
                                headers={"User-Agent": "Mozilla/5.0 (TruthLens image check)"})
        except requests.RequestException:
            raise HTTPException(502, "Couldn't download the image from its website.")
        with resp:
            # The name could resolve to a different address the second time (DNS rebinding),
            # so the address actually connected to is checked before anything is read.
            if not _connected_to_public(resp):
                raise HTTPException(400, "That image link does not point to a public website.")
            if resp.is_redirect:
                url = urljoin(url, resp.headers.get("location", ""))
                continue
            if resp.status_code != 200:
                raise HTTPException(502, f"The image's website answered {resp.status_code}.")
            data = bytearray()
            for chunk in resp.iter_content(64 * 1024):
                data += chunk
                if len(data) > MAX_IMAGE_BYTES:
                    raise HTTPException(413, "The image is larger than 15 MB.")
            return bytes(data)
    raise HTTPException(502, "The image link redirects too many times.")


@router.post("/image/analyze-url")
def analyze_image_url(req: ImageUrlRequest):
    name = unquote(PurePosixPath(urlparse(req.url).path).name)[:120] or urlparse(req.url).hostname or "image"
    return check_image(read_image(fetch_image_url(req.url.strip()), name), name, req.explain)
