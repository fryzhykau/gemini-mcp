# Gemini MCP Server

An MCP (Model Context Protocol) server that exposes Google Gemini capabilities as tools for Claude Code.

## Features

- **Image Generation**: Generate images using Google's Imagen 3 model
- **Text Generation**: Generate text using Gemini models
- **Image Analysis**: Analyze images using Gemini's vision capabilities
- **Text Embeddings**: Generate embeddings for semantic search and similarity

## Installation

1. Make sure you have `uv` installed
2. Get a Google API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
3. Set up your API key (choose one method):
   - Create a `.env` file in the project directory with `GOOGLE_API_KEY=your-key`
   - Or set `GOOGLE_API_KEY` as a system environment variable

## Setup

### Option 1: Using `claude mcp add` (Recommended)

```bash
claude mcp add gemini-mcp uv run --directory /path/to/gemini-mcp gemini-mcp
```

### Option 2: Manual Configuration

Add to `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "gemini": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/gemini-mcp", "gemini-mcp"]
    }
  }
}
```

Replace `/path/to/gemini-mcp` with the actual path to this directory.

## API Key Configuration

The server looks for `GOOGLE_API_KEY` in this order:
1. `.env` file in the project directory
2. System environment variables

Create a `.env` file:
```bash
cp .env.example .env
# Edit .env and add your API key
```

## Environment Variables

- `GOOGLE_API_KEY` (required): Your Google AI API key
- `GEMINI_OUTPUT_DIR` (optional): Default directory for generated files

## Available Tools

### generate_image

Generate images using Imagen 3.

**Parameters:**
- `prompt` (required): Text description of the image
- `output_format`: "file" | "base64" | "both" (default: "file")
- `output_path`: Directory to save images
- `aspect_ratio`: "1:1" | "16:9" | "9:16" | "4:3" | "3:4"

### generate_text

Generate text using Gemini models.

**Parameters:**
- `prompt` (required): The prompt/question
- `model`: Model to use (default: "gemini-2.0-flash")
- `system_instruction`: Optional system prompt
- `temperature`: 0.0-2.0 (default: 1.0)
- `max_tokens`: Maximum output tokens

### analyze_image

Analyze images using Gemini's vision capabilities.

**Parameters:**
- `image_path` (required): Path to the image file
- `prompt`: Question about the image (default: "Describe this image")
- `model`: Model to use (default: "gemini-2.0-flash")

### generate_embeddings

Generate text embeddings.

**Parameters:**
- `text` (required): Text to embed (string or list)
- `model`: Embedding model (default: "text-embedding-004")
- `task_type`: "retrieval_query" | "retrieval_document" | "semantic_similarity" | "classification" | "clustering"

## Development

Run the server directly:

```bash
uv run gemini-mcp
```

## License

MIT
