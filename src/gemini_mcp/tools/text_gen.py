"""Text generation tool using Gemini models."""

from typing import Optional

from google import genai
from pydantic import BaseModel, Field

from ..utils import get_client


class TextGenParams(BaseModel):
    """Parameters for text generation."""
    prompt: str = Field(..., description="The prompt/question to send to Gemini")
    model: str = Field(
        default="gemini-2.0-flash",
        description="Model to use for generation"
    )
    system_instruction: Optional[str] = Field(
        default=None,
        description="Optional system prompt to guide the model"
    )
    temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="Temperature for generation (0.0-2.0)"
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of output tokens"
    )


async def generate_text(
    prompt: str,
    model: str = "gemini-2.0-flash",
    system_instruction: Optional[str] = None,
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
) -> dict:
    """
    Generate text using a Gemini model.

    Args:
        prompt: The prompt/question to send to Gemini
        model: Model to use (default: gemini-2.0-flash)
        system_instruction: Optional system prompt
        temperature: Temperature for generation (0.0-2.0)
        max_tokens: Maximum output tokens

    Returns:
        Dictionary with generated text and metadata
    """
    client = get_client()

    # Build generation config
    config_params = {"temperature": temperature}
    if max_tokens is not None:
        config_params["max_output_tokens"] = max_tokens

    config = genai.types.GenerateContentConfig(
        system_instruction=system_instruction,
        **config_params,
    )

    # Generate response
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )

    finish_reason = None
    if response.candidates and response.candidates[0].finish_reason:
        finish_reason = response.candidates[0].finish_reason.name

    return {
        "text": response.text,
        "model": model,
        "prompt": prompt,
        "finish_reason": finish_reason,
    }
