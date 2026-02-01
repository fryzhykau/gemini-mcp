"""Image analysis/vision tool using Gemini."""

from typing import Optional

from pydantic import BaseModel, Field

from ..utils import get_client, load_image_for_gemini


class VisionParams(BaseModel):
    """Parameters for image analysis."""
    image_path: str = Field(..., description="Path to the image file to analyze")
    prompt: str = Field(
        default="Describe this image in detail.",
        description="Question or instruction about the image"
    )
    model: str = Field(
        default="gemini-2.0-flash",
        description="Model to use for analysis"
    )


async def analyze_image(
    image_path: str,
    prompt: str = "Describe this image in detail.",
    model: str = "gemini-2.0-flash",
) -> dict:
    """
    Analyze an image using Gemini's vision capabilities.

    Args:
        image_path: Path to the image file
        prompt: Question or instruction about the image
        model: Model to use (default: gemini-2.0-flash)

    Returns:
        Dictionary with analysis text and metadata
    """
    client = get_client()

    # Load the image as a Part
    image_part = load_image_for_gemini(image_path)

    # Generate response with image
    response = client.models.generate_content(
        model=model,
        contents=[prompt, image_part],
    )

    return {
        "analysis": response.text,
        "model": model,
        "image_path": image_path,
        "prompt": prompt,
    }
