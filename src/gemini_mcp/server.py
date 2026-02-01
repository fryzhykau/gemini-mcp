"""Main MCP server for Gemini tools."""

import asyncio
import json
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from .tools import generate_image, generate_text, analyze_image, generate_embeddings


# Create the MCP server
server = Server("gemini-mcp")


# Define tool schemas
TOOLS = [
    Tool(
        name="generate_image",
        description="Generate images using Google's Imagen model. Creates high-quality images from text descriptions.",
        inputSchema={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text description of the image to generate"
                },
                "output_format": {
                    "type": "string",
                    "enum": ["file", "base64", "both"],
                    "default": "file",
                    "description": "Output format: file path, base64 data, or both"
                },
                "output_path": {
                    "type": "string",
                    "description": "Directory to save images (optional)"
                },
                "aspect_ratio": {
                    "type": "string",
                    "enum": ["1:1", "16:9", "9:16", "4:3", "3:4"],
                    "default": "1:1",
                    "description": "Aspect ratio for the generated image"
                }
            },
            "required": ["prompt"]
        }
    ),
    Tool(
        name="generate_text",
        description="Generate text using Google Gemini models. Useful for getting a second opinion, creative writing, or specialized knowledge.",
        inputSchema={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The prompt/question to send to Gemini"
                },
                "model": {
                    "type": "string",
                    "default": "gemini-2.0-flash",
                    "description": "Model to use (e.g., gemini-2.0-flash, gemini-1.5-pro)"
                },
                "system_instruction": {
                    "type": "string",
                    "description": "Optional system prompt to guide the model"
                },
                "temperature": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 2.0,
                    "default": 1.0,
                    "description": "Temperature for generation (0.0-2.0)"
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum number of output tokens"
                }
            },
            "required": ["prompt"]
        }
    ),
    Tool(
        name="analyze_image",
        description="Analyze and understand images using Gemini's vision capabilities. Can describe images, answer questions about them, extract text, and more.",
        inputSchema={
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "Path to the image file to analyze"
                },
                "prompt": {
                    "type": "string",
                    "default": "Describe this image in detail.",
                    "description": "Question or instruction about the image"
                },
                "model": {
                    "type": "string",
                    "default": "gemini-2.0-flash",
                    "description": "Model to use for analysis"
                }
            },
            "required": ["image_path"]
        }
    ),
    Tool(
        name="generate_embeddings",
        description="Generate text embeddings using Gemini. Useful for semantic search, clustering, and similarity comparisons.",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}}
                    ],
                    "description": "Text to embed (string or list of strings)"
                },
                "model": {
                    "type": "string",
                    "default": "text-embedding-004",
                    "description": "Embedding model to use"
                },
                "task_type": {
                    "type": "string",
                    "enum": [
                        "retrieval_query",
                        "retrieval_document",
                        "semantic_similarity",
                        "classification",
                        "clustering"
                    ],
                    "default": "retrieval_document",
                    "description": "Type of task for embedding optimization"
                }
            },
            "required": ["text"]
        }
    ),
]


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Handle tool calls."""
    try:
        if name == "generate_image":
            result = await generate_image(
                prompt=arguments["prompt"],
                output_format=arguments.get("output_format", "file"),
                output_path=arguments.get("output_path"),
                aspect_ratio=arguments.get("aspect_ratio", "1:1"),
            )
        elif name == "generate_text":
            result = await generate_text(
                prompt=arguments["prompt"],
                model=arguments.get("model", "gemini-2.0-flash"),
                system_instruction=arguments.get("system_instruction"),
                temperature=arguments.get("temperature", 1.0),
                max_tokens=arguments.get("max_tokens"),
            )
        elif name == "analyze_image":
            result = await analyze_image(
                image_path=arguments["image_path"],
                prompt=arguments.get("prompt", "Describe this image in detail."),
                model=arguments.get("model", "gemini-2.0-flash"),
            )
        elif name == "generate_embeddings":
            result = await generate_embeddings(
                text=arguments["text"],
                model=arguments.get("model", "text-embedding-004"),
                task_type=arguments.get("task_type", "retrieval_document"),
            )
        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

        return [TextContent(type="text", text=json.dumps(result, indent=2))]

    except Exception as e:
        error_msg = f"Error executing {name}: {str(e)}"
        return [TextContent(type="text", text=error_msg)]


def main():
    """Main entry point for the MCP server."""
    async def run():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )

    asyncio.run(run())


if __name__ == "__main__":
    main()
