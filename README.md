# Detecting Fake Text

An intelligent system for identifying AI-generated content using advanced language model analysis techniques.

## Overview

This project provides a comprehensive solution for detecting artificially generated text by analyzing linguistic patterns and probability distributions. The system leverages state-of-the-art language models to distinguish between human-written and machine-generated content.

## Features

- **Multi-Model Support**: Compatible with GPT-2 and BERT architectures
- **Real-time Analysis**: Live detection through an intuitive web interface  
- **Extensible Architecture**: Easy integration of custom detection models
- **Probability Visualization**: Detailed insights into text generation patterns
- **RESTful API**: Programmatic access for integration with other applications

## Getting Started

### Prerequisites

Ensure you have Python 3.6 or higher installed on your system.

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kavish0705/detecting-fake-text.git
cd detecting-fake-text
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Quick Launch

To start the detection service with the default GPT-2 model:

```bash
python server.py
```

Access the web interface at: `http://localhost:5001/client/index.html`

### Alternative Model Configuration

For BERT-based detection:

```bash
python server.py --model BERT
```

## Configuration Options

The server accepts various command-line parameters for customization:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Select detection model (`gpt-2-small`, `BERT`, or custom) | `gpt-2-small` |
| `--port` | Specify server port | `5001` |
| `--address` | Set server address | `localhost` |
| `--nodebug` | Disable debug mode | `False` |
| `--nocache` | Disable caching | `False` |
| `--no_cors` | Disable CORS support | `False` |
| `--dir` | Set working directory | Current directory |

### Example Usage

```bash
python server.py --model BERT --port 8080 --nodebug True
```

## Development

### Adding Custom Models

1. Navigate to `backend/api.py`
2. Create a new class inheriting from `AbstractLanguageChecker`
3. Implement required methods: `check_probabilities` and `postprocess`
4. Register your model using the `@register_api(name="YOUR_MODEL_NAME")` decorator

### Frontend Development

The user interface source code is located in `client/src/`.

#### Setup Development Environment

```bash
cd client/src
npm install
```

#### Building the Frontend

```bash
rm -rf client/dist
cd client/src/
npm run build
cd ../..
```

## Architecture

The system consists of two main components:

- **Backend**: Flask-based API server handling model inference and text analysis
- **Frontend**: React-based web application providing an interactive user interface

## API Reference

The detection service exposes RESTful endpoints for programmatic access:

- `POST /api/analyze` - Submit text for analysis
- `GET /api/models` - List available detection models
- `GET /api/health` - Check service status
