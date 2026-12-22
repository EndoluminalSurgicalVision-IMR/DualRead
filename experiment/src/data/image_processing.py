"""Shared image-processing contract.

Every method reads images identically; there is NO per-method resolution or
augmentation.  VL-Calibration's corrupted/augmented images and RAC's corrupted
views live only in their own training branches -- the *clean* image input is
byte-for-byte the same across methods, and any extra forward is metered
separately.

Frozen parameters:
  * read through the Qwen3-VL processor;
  * deterministic grayscale -> RGB;
  * preserve aspect ratio;
  * min_pixels = 262144, max_pixels = 1048576;
  * no random crop / flip / color jitter;
  * record the actual visual-token-count distribution.

Pillow is only needed at data-build / rollout time (the pure-logic tests do not
import it), so it is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

MIN_PIXELS = 262_144
MAX_PIXELS = 1_048_576
IMAGE_PROCESSING_VERSION = "qwen3vl.imgproc.v1"


@dataclass(frozen=True)
class ImageProcessingConfig:
    min_pixels: int = MIN_PIXELS
    max_pixels: int = MAX_PIXELS
    convert_grayscale_to_rgb: bool = True
    preserve_aspect_ratio: bool = True
    random_augmentation: bool = False   # invariant: never True for the shared path

    def to_qwen_vl_utils_kwargs(self) -> dict:
        """Kwargs consumed by ``qwen_vl_utils.process_vision_info`` / the processor."""
        return {"min_pixels": self.min_pixels, "max_pixels": self.max_pixels}


DEFAULT_IMAGE_CONFIG = ImageProcessingConfig()


def load_rgb(image_path: str):
    """Load an image and deterministically convert to RGB (no resizing here).

    Resizing / token budgeting is delegated to the Qwen3-VL processor so the
    resize algorithm matches training and eval exactly; this helper only fixes
    the grayscale->RGB convention.  Returns a ``PIL.Image``.
    """
    from PIL import Image  # lazy import

    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


@lru_cache(maxsize=None)
def image_sha256(image_path: str) -> str:
    """SHA256 of the raw image *bytes* on disk (matches manifest ``image_sha256``).

    Cached: many QAs share one image (SLAKE has ~642 images over ~7k QAs), so we
    hash each file at most once per build.
    """
    from .hashing import sha256_file

    return sha256_file(image_path)
