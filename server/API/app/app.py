from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse, HTMLResponse

import uvicorn
import tempfile
import shutil
import os
import warnings
import librosa

from app.src.deepfake import infa_deepfake

warnings.filterwarnings("ignore")


app = FastAPI(
    title="DeepFake",
    description="FastAPI",
    version="0.115.4"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"Fast API": "API is woorking"}


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
warnings.filterwarnings("ignore")


@app.post("/depfake1")
async def deepfake(audio_file: UploadFile = File(...)):
    try:
        temp_dir = tempfile.mkdtemp()
        temp_file_path = os.path.join(temp_dir, audio_file.filename)

        with open(temp_file_path, "wb") as temp_file:
            shutil.copyfileobj(audio_file.file, temp_file)

        sound_sample, sr = librosa.load(temp_file_path, sr=16000)
        shutil.rmtree(temp_dir, ignore_errors=True)

        return {"sound_sample": len(sound_sample)}

    except Exception as e:
        return {"error": str(e)}


@app.post("/depfake")
async def deepfake(audio_file: UploadFile = File(...)):
    temp_dir = None
    try:
        temp_dir = tempfile.mkdtemp()
        temp_file_path = os.path.join(temp_dir, audio_file.filename)

        with open(temp_file_path, "wb") as temp_file:
            shutil.copyfileobj(audio_file.file, temp_file)

        sound_sample, sr = librosa.load(temp_file_path, sr=16000)
        print(sound_sample)

        status, message, confidence = infa_deepfake(temp_file_path)
        print("masage:", message)
        print("confidence:", confidence)

        if status == 1:
            return {
                "status": 1,
                "Message": str(message),
                "confidence": float(confidence),
            }
        else:
            return {
                "status": 0,
                "Message": str(message),
                "confidence": float(confidence),
            }

    except Exception as e:
        print("app")
        return {
            "status": 0,
            "Message": str(e),
            "confidence": 0.0,
        }

    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)