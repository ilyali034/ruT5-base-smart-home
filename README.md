# ruT5-base-smart-home

<p align="center">
  <strong>Russian natural-language interface for smart-home function calling</strong>
  <br />
  A sequence-to-sequence model that converts Russian user commands into structured function calls.
</p>

<p align="center">
  <a href="https://huggingface.co/ilyali034/ruT5-base-smart-home"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow" alt="Hugging Face model" /></a>
  <a href="https://github.com/ilyali034/ruT5-base-smart-home"><img src="https://img.shields.io/badge/GitHub-Repository-181717?logo=github" alt="GitHub repository" /></a>
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c?logo=pytorch" alt="PyTorch 2.5.1" />
  <img src="https://img.shields.io/badge/Docker-supported-2496ED?logo=docker" alt="Docker supported" />
</p>

---

## Overview

**ruT5-base-smart-home** is a Russian-language model for interpreting smart-home commands. It maps a natural-language request to a structured representation that can be consumed by a smart-home backend.

Example use cases:

- Controlling lights and other smart devices.
- Converting user requests into backend function calls.
- Building a natural-language interface for a home automation system.
- Integrating an NLU component into an assistant, gateway, or IoT platform.

The model is published on Hugging Face: **[ilyali034/ruT5-base-smart-home](https://huggingface.co/ilyali034/ruT5-base-smart-home)**.

## Model evaluation

Evaluation on the held-out test set (**1,290 examples**):

| Metric | Score |
|:---|---:|
| Exact match (canonical JSON) | **0.828** |
| Valid JSON rate | **1.000** |
| Function name F1 (micro) | **0.993** |
| Main function accuracy | **0.997** |
| Arguments accuracy | **0.792** |
| Token F1 | **0.956** |
| BLEU | **97.3** |
| chrF | **96.9** |

These scores describe the reported test evaluation. Results on a new smart-home domain, device schema, or production traffic may differ.

## Architecture

At a high level, the inference pipeline is:

```mermaid
flowchart LR
    A["Russian user command"] --> B["Input preprocessing"]
    B --> C["ruT5 sequence-to-sequence model"]
    C --> D["Generated structured output"]
    D --> E["JSON parsing"]
    E --> F["Smart-home backend"]
```

The repository provides:

- `inference.py` — model loading, preprocessing, generation, and JSON parsing.
- `app.py` — FastAPI inference service.
- `Dockerfile` — container image for serving.
- `docker-compose.yml` — default deployment configuration.
- `docker-compose.gpu.yml` — optional NVIDIA GPU configuration.

## Quick start: Python

Python **3.10+** is recommended. Install the dependencies:

```bash
pip install -r requirements.txt
```

Load the model directly from Hugging Face:

```python
from inference import SmartHomeModel

model = SmartHomeModel("ilyali034/ruT5-base-smart-home")

result = model.predict("включи свет на кухне")
print(result)
```

The first run downloads the model files from Hugging Face. Subsequent runs can reuse the local Hugging Face cache.

You can also download the repository snapshot explicitly:

```python
from huggingface_hub import snapshot_download
from inference import SmartHomeModel

model_path = snapshot_download("ilyali034/ruT5-base-smart-home")
model = SmartHomeModel(model_path)

print(model.predict("включи свет на кухне"))
```

## Run as a REST API

The repository includes a FastAPI service. Start it locally:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

When the application starts, it loads the model once and keeps it in memory. API documentation is available at:

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- OpenAPI schema: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

### Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"query": "включи свет на кухне"}'
```

The response contains the generated text and the parsed function-call structure:

```json
{
  "text": "...",
  "calls": []
}
```

The values above illustrate the response shape; the actual generated content depends on the input.

## Docker deployment

Docker is the recommended way to run the API as an isolated service. The default image is optimized for CPU inference. A separate CUDA image and Compose override are provided for NVIDIA GPU deployments.

### Requirements

- Docker Engine.
- Docker Compose v2.
- Internet access on the first start to download model weights from Hugging Face.
- For GPU inference: an NVIDIA GPU, a compatible host driver, NVIDIA Container Toolkit, and a recent Docker Compose v2 release with GPU support.

### 1. Build and start

Clone the repository:

```bash
git clone https://github.com/ilyali034/ruT5-base-smart-home.git
cd ruT5-base-smart-home
```

Build and start the service:

```bash
docker compose up --build -d
```

Follow the startup logs:

```bash
docker compose logs -f smart-home-api
```

The model is downloaded when the container starts for the first time. Its Hugging Face cache is stored in a named Docker volume, so it is reused after container recreation.

### 2. Check the service

```bash
curl http://localhost:8000/health
```

Example health response after the model has loaded (the device value reflects the actual runtime device):

```json
{
  "status": "ok",
  "model": "ilyali034/ruT5-base-smart-home",
  "device": "cpu"
}
```

Send an inference request:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"query": "включи свет на кухне"}'
```

### 3. Enable NVIDIA GPU

Make sure Docker can access the host GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Start the service with the GPU override:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

The override switches the build to `Dockerfile.gpu`, enables GPU passthrough, and sets `DEVICE=cuda`. The GPU image uses a CUDA-enabled PyTorch runtime. To return to CPU mode, start the default Compose configuration.

### 4. Stop the service

```bash
docker compose down
```

To also remove the downloaded model cache:

```bash
docker compose down -v
```

> **Note:** Removing volumes forces the model to be downloaded again on the next start.

## Configuration

The service can be configured through environment variables:

| Variable | Default | Description |
|:---|:---|:---|
| `MODEL_ID` | `ilyali034/ruT5-base-smart-home` | Hugging Face model ID or local model directory |
| `DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `MAX_NEW_TOKENS` | `160` | Maximum number of generated tokens |
| `HF_HOME` | `/models/huggingface` in Docker | Hugging Face cache directory |
| `PORT` | `8000` | API listening port inside the container |
| `LOG_LEVEL` | `INFO` | Application log level |

For example, to change the host port:

```bash
PORT=8080 docker compose up -d
```

The API will then be available at `http://localhost:8080`.

## Production integration

A typical deployment can place the model service behind an API gateway or reverse proxy:

```mermaid
flowchart TB
    Client["Smart-home app / voice assistant"] --> Gateway["API gateway / reverse proxy"]
    Gateway --> API["FastAPI container"]
    API --> Model["ruT5 model"]
    API --> Backend["Smart-home backend"]
    Backend --> Devices["IoT devices"]
```

Recommended production practices:

1. **Keep inference separate from device control.** The model should generate structured intent; a backend service should validate and execute allowed actions.
2. **Validate every generated call.** Check function names, argument types, device identifiers, permissions, and allowed parameter ranges before execution.
3. **Protect the API.** Do not expose the container directly to the public internet. Put it behind HTTPS, authentication, rate limiting, and network access controls.
4. **Monitor the service.** Collect request latency, error rate, resource usage, and model-loading logs.
5. **Plan capacity.** Model weights are loaded into memory at startup. Size RAM/VRAM for the model and expected concurrency, and benchmark on the target hardware.
6. **Persist the model cache.** Keep the named Docker volume to avoid downloading model weights on every deployment.

The included API is an inference service, not a complete smart-home authorization or device-execution layer. Do not execute model-generated output without backend validation.

## Limitations

- The model is evaluated on the reported test set; production performance depends on real user phrasing and the target device/function schema.
- The model generates structured output but does not connect to or control physical devices by itself.
- The API example is a starting point. Production deployments should add authentication, request tracing, rate limiting, and operational monitoring appropriate to their environment.

## License

See the repository and [Hugging Face model page](https://huggingface.co/ilyali034/ruT5-base-smart-home) for model and code licensing information.
