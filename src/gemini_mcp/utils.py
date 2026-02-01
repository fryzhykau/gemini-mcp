"""Shared utilities for Gemini MCP server."""

import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from PIL import Image


def _load_env():
    """Load environment variables from .env file."""
    # Try loading from package directory first
    package_dir = Path(__file__).parent.parent.parent
    env_file = package_dir / ".env"
    if env_file.exists():
        load_dotenv(env_file)
        return

    # Fall back to current working directory
    cwd_env = Path.cwd() / ".env"
    if cwd_env.exists():
        load_dotenv(cwd_env)


# Load .env on module import
_load_env()

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Get or create the Gemini API client."""
    global _client
    if _client is None:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is required")
        _client = genai.Client(api_key=api_key)
    return _client


def get_output_dir() -> Path:
    """Get the default output directory for generated files."""
    output_dir = os.environ.get("GEMINI_OUTPUT_DIR")
    if output_dir:
        path = Path(output_dir)
    else:
        path = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_image(image_path: str) -> Image.Image:
    """Load an image from a file path."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return Image.open(path)


def load_image_for_gemini(image_path: str) -> genai.types.Part:
    """Load an image and prepare it for Gemini API."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Read the image bytes and determine mime type
    with open(path, "rb") as f:
        image_data = f.read()

    suffix = path.suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_types.get(suffix, "image/png")

    return genai.types.Part.from_bytes(data=image_data, mime_type=mime_type)


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Convert a PIL Image to base64 string."""
    import io
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def save_image(image: Image.Image, output_path: Path, filename: str) -> Path:
    """Save a PIL Image to a file."""
    output_path.mkdir(parents=True, exist_ok=True)
    file_path = output_path / filename
    image.save(file_path)
    return file_path


def generate_unique_filename(prefix: str = "gemini", extension: str = ".png") -> str:
    """Generate a unique filename using timestamp."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{prefix}_{timestamp}{extension}"
