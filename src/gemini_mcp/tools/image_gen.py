"""Image generation tool using Gemini's Imagen model."""

from pathlib import Path
from typing import Literal, Optional

from google import genai
from pydantic import BaseModel, Field

from ..utils import get_client, get_output_dir, image_to_base64, generate_unique_filename


class ImageGenParams(BaseModel):
    """Parameters for image generation."""
    prompt: str = Field(..., description="Text description of image to generate")
    output_format: Literal["file", "base64", "both"] = Field(
        default="file",
        description="Output format: file path, base64 data, or both"
    )
    output_path: Optional[str] = Field(
        default=None,
        description="Directory to save images (default: current dir or GEMINI_OUTPUT_DIR)"
    )
    aspect_ratio: Literal["1:1", "16:9", "9:16", "4:3", "3:4"] = Field(
        default="1:1",
        description="Aspect ratio for generated image"
    )


async def generate_image(
    prompt: str,
    output_format: Literal["file", "base64", "both"] = "file",
    output_path: Optional[str] = None,
    aspect_ratio: Literal["1:1", "16:9", "9:16", "4:3", "3:4"] = "1:1",
) -> dict:
    """
    Generate an image using Gemini's Imagen model.

    Args:
        prompt: Text description of image to generate
        output_format: "file", "base64", or "both"
        output_path: Directory to save images
        aspect_ratio: Aspect ratio for the image

    Returns:
        Dictionary with file_path and/or base64_data depending on output_format
    """
    client = get_client()

    # Generate the image using Imagen 3
    result = client.models.generate_images(
        model="imagen-3.0-generate-002",
        prompt=prompt,
        config=genai.types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio=aspect_ratio,
            safety_filter_level="BLOCK_ONLY_HIGH",
            person_generation="ALLOW_ADULT",
        ),
    )

    if not result.generated_images:
        raise ValueError("No images were generated")

    generated_image = result.generated_images[0]
    pil_image = generated_image.image._pil_image

    response = {}

    # Save to file if requested
    if output_format in ("file", "both"):
        save_dir = Path(output_path) if output_path else get_output_dir()
        filename = generate_unique_filename("imagen", ".png")
        file_path = save_dir / filename
        save_dir.mkdir(parents=True, exist_ok=True)
        pil_image.save(file_path)
        response["file_path"] = str(file_path.absolute())

    # Include base64 if requested
    if output_format in ("base64", "both"):
        response["base64_data"] = image_to_base64(pil_image)
        response["mime_type"] = "image/png"

    response["prompt"] = prompt
    response["aspect_ratio"] = aspect_ratio

    return response
