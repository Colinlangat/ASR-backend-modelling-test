# server.py
"""
Whisper Transcription API using FastAPI + Modal + Hugging Face Transformers
Author: Collins Kipkoech
Description:
  - Receives raw audio bytes (.wav)
  - Transcribes audio using a fine-tuned Whisper-large model from Hugging Face
  - Returns transcription as JSON
  - Optimized for GPU (A10G) on Modal
"""

import os
import tempfile
import modal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline

# -----------------------------
# Modal setup
# -----------------------------
app = modal.App("whisper-transcribe-fastapi-gpu")

# Define image with dependencies
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")  # Required for audio decoding
    .pip_install(
        "fastapi==0.115.0",
        "uvicorn==0.30.0",
        "transformers",
        "torch",
        "soundfile",
    )
)

# -----------------------------
# FastAPI app setup
# -----------------------------
web_app = FastAPI(title="Whisper ASR API (GPU Accelerated)")

# Enable CORS for Flutter and external requests
web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# App state (to store model)
# -----------------------------
class State:
    model = None

state = State()


def get_model():
    """Load Whisper model only once per container (GPU)."""
    if state.model is None:
        print("🔹 Setting Hugging Face access token...")
        os.environ["HF_TOKEN"] = ""

        print("🔹 Loading fine-tuned Whisper-large model from Hugging Face on GPU...")
        state.model = pipeline(
            "automatic-speech-recognition",
            model="cdli/whisper-large-v3_finetuned_kenyan_english_nonstandard_speech_v0.9",
            token=os.environ["HF_TOKEN"],
            device=0,  # ✅ Use GPU
        )
        print("✅ Fine-tuned Whisper-large model loaded successfully on GPU.")
    return state.model


# -----------------------------
# Transcription endpoint
# -----------------------------
@web_app.post("/transcribe")
async def transcribe(request: Request):
    """
    Accepts raw audio bytes (.wav)
    Returns: JSON with transcription text
    """
    try:
        body = await request.body()
        if not body:
            return JSONResponse({"error": "Empty request body"}, status_code=400)

        # Save uploaded audio temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(body)
            tmp_path = tmp.name

        # Transcribe using GPU model
        model = get_model()
        print(f"🔹 Transcribing: {tmp_path}")
        result = model(tmp_path)
        transcription = result.get("text", "")

        # Cleanup
        try:
            os.remove(tmp_path)
        except OSError:
            pass

        return {"transcription": transcription}

    except Exception as e:
        print(f"❌ Error during transcription: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)


# -----------------------------
# Health check endpoint
# -----------------------------
@web_app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


# -----------------------------
# Serve ASGI app on Modal (GPU)
# -----------------------------
@app.function(
    image=image,
    gpu="A10G",              # ⚡ Use NVIDIA A10G GPU
    memory=16384,            # 16 GB RAM
    timeout=600,             # 10 min max runtime
    allow_concurrent_inputs=10,  # handle concurrent requests
)
@modal.asgi_app()
def serve_asgi_app():
    """Entrypoint for Modal deployment."""
    get_model()  # Preload model on startup
    return web_app
