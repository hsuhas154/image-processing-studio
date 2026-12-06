"""Reading and writing ordinary image files (PNG, JPEG, TIFF, BMP, WebP).

Design choices
--------------
* OpenCV does the decoding, with ``IMREAD_UNCHANGED`` so 16-bit data and the channel count
  survive. Images are decoded from bytes (``cv2.imdecode``), which handles non-ASCII paths on
  every platform and lets the app decode uploads without touching the file system. Pillow is
  the fallback for formats the OpenCV build cannot decode.
* Arrays are returned in RGB order (OpenCV's BGR is converted in exactly one place) and in
  their native dtype. Conversion to ``float64`` happens in the algorithms, not here.
* Writing a float image requires an explicit target dtype, so an image in [0, 4095] can never
  be silently truncated to 8 bits.

Georeferenced satellite products are handled by :mod:`ipstudio.io.raster_io`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from ipstudio.core.validation import ensure_image
from ipstudio.io.color import rgb_to_gray

__all__ = ["SUPPORTED_EXTENSIONS", "decode_image", "encode_image", "read_image", "write_image"]

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")

ColorMode = Literal["unchanged", "gray", "rgb"]
_WRITABLE_DTYPES = (np.uint8, np.uint16)


def read_image(path: str | Path, mode: ColorMode = "unchanged") -> np.ndarray:
    """Read an image file.

    Parameters
    ----------
    path : str or Path
        Image file.
    mode : {"unchanged", "gray", "rgb"}
        ``"unchanged"`` keeps grayscale as ``(H, W)`` and colour as ``(H, W, 3)`` RGB;
        ``"gray"`` converts colour to BT.601 luma; ``"rgb"`` replicates grayscale to three
        channels.

    Returns
    -------
    np.ndarray
        Image in its native dtype (``uint8`` or ``uint16`` for most files).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    return decode_image(path.read_bytes(), mode=mode, source=str(path))


def decode_image(
    buffer: bytes, mode: ColorMode = "unchanged", source: str = "<bytes>"
) -> np.ndarray:
    """Decode an encoded image (file contents or an upload) into an RGB or grayscale array."""
    array = cv2.imdecode(np.frombuffer(buffer, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    array = _decode_with_pillow(buffer, source) if array is None else _bgr_to_rgb(array)
    return _apply_mode(array, mode)


def write_image(path: str | Path, image: np.ndarray, *, dtype: type | None = None) -> Path:
    """Write an image, creating parent folders.

    Parameters
    ----------
    path : str or Path
        Destination; the extension selects the format.
    image : np.ndarray
        ``(H, W)`` or ``(H, W, 3)`` RGB array.
    dtype : {numpy.uint8, numpy.uint16}, optional
        Target dtype. Required for floating-point input (values are rounded and clipped to the
        dtype range); integer input is written as is when omitted.

    Returns
    -------
    Path
        The written path.
    """
    path = Path(path)
    encoded = encode_image(image, path.suffix, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return path


def encode_image(image: np.ndarray, extension: str = ".png", *, dtype: type | None = None) -> bytes:
    """Encode an image to bytes (for downloads); see :func:`write_image` for the rules."""
    ensure_image(image, "image")
    if image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError(f"Only 1- or 3-channel images can be encoded; got {image.shape}.")
    array = _to_storage_dtype(image, dtype)
    if array.ndim == 3 and array.shape[2] == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    extension = extension if extension.startswith(".") else f".{extension}"
    ok, encoded = cv2.imencode(extension.lower(), array)
    if not ok:
        raise ValueError(f"OpenCV could not encode the image as '{extension}'.")
    return encoded.tobytes()


def _bgr_to_rgb(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return array
    channels = array.shape[2]
    if channels == 1:
        return array[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    if channels == 4:
        return cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)  # alpha is not used by any algorithm
    raise ValueError(f"Unsupported channel count {channels}.")


def _decode_with_pillow(buffer: bytes, source: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(buffer)) as img:
            if img.mode in ("I;16", "I;16B", "I;16L", "I"):
                return np.asarray(img, dtype=np.uint16)
            return np.asarray(img.convert("L" if img.mode in ("L", "1") else "RGB"))
    except Exception as exc:  # Pillow raises several unrelated exception types
        raise ValueError(f"Could not decode image {source}: {exc}") from exc


def _apply_mode(array: np.ndarray, mode: ColorMode) -> np.ndarray:
    if mode == "unchanged":
        return array
    if mode == "gray":
        if array.ndim == 2:
            return array
        gray = rgb_to_gray(array)
        return _round_to(gray, array.dtype) if np.issubdtype(array.dtype, np.integer) else gray
    if mode == "rgb":
        return array if array.ndim == 3 else np.repeat(array[:, :, None], 3, axis=2)
    raise ValueError(f"mode must be 'unchanged', 'gray' or 'rgb'; got {mode!r}.")


def _round_to(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    info = np.iinfo(dtype)
    return np.clip(np.rint(values), info.min, info.max).astype(dtype)


def _to_storage_dtype(image: np.ndarray, dtype: type | None) -> np.ndarray:
    if dtype is None:
        if image.dtype not in _WRITABLE_DTYPES:
            raise ValueError(
                f"Images of dtype {image.dtype} need an explicit dtype (numpy.uint8 or "
                "numpy.uint16); scale the values to that range first."
            )
        return image
    if dtype not in _WRITABLE_DTYPES:
        raise ValueError(f"dtype must be numpy.uint8 or numpy.uint16; got {dtype!r}.")
    return _round_to(image, np.dtype(dtype))
