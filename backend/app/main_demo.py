import asyncio
import uuid
import os
import shutil
from pathlib import Path
import zipfile
import time
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

# --- Demo Mode Application Setup ---
app = FastAPI(title="SmartTrain API - Demo Mode")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs = {}

# --- Model and Method Lists ---
STUDENT_MODELS = {
    "Upload Your Own Model": "local_upload",
    "TinyLlama-1.1B": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "DistilGPT-2": "distilgpt2",
    "BERT-Tiny": "prajjwal1/bert-tiny"
}

TEACHER_MODELS = {
    "GPT-2 Medium": "gpt2-medium",
    "Falcon-RW-1B": "tiiuae/falcon-rw-1b",
}

OPTIMIZATION_METHODS = {
    "lora": "LoRA (Efficient Fine-Tuning)",
    "qlora": "QLoRA (Quantized, Memory-Efficient)",
    "moe": "Mixture of Experts (MoE) - Conceptual",
    "kd": "Knowledge Distillation (Teacher-Student)",
    "grpo": "GRPO (Conceptual)",
}

def recommend_method(model_id: str):
    if "distilgpt2" in model_id.lower(): return "kd"
    if "1b" in model_id.lower() or model_id == "local_upload": return "qlora"
    if "bert" in model_id.lower(): return "lora"
    return "lora"

def simulate_training(job_id: str, student_model_id: str, dataset_path: str, optimization_method: str,
                      teacher_model_id: str = None):
    """Simulate a training process with realistic progress updates"""

    try:
        print(f"[DEMO] Starting simulated training for job {job_id}")

        # Phase 1: Initialization
        jobs[job_id]['status'] = 'INITIALIZING'
        time.sleep(2)

        # Phase 2: Loading models
        jobs[job_id]['status'] = 'LOADING_MODELS'
        jobs[job_id]['progress'] = 10
        time.sleep(3)

        # Phase 3: Processing dataset
        jobs[job_id]['status'] = 'PROCESSING_DATASET'
        jobs[job_id]['progress'] = 25
        time.sleep(2)

        # Phase 4: Training simulation
        jobs[job_id]['status'] = 'TRAINING'

        # Simulate training progress
        training_steps = [30, 45, 60, 75, 85, 95]
        for step in training_steps:
            jobs[job_id]['progress'] = step
            time.sleep(2)  # Each "epoch"
            print(f"[DEMO] Job {job_id} | Progress: {step}% | Loss: {3.5 - step/50:.3f}")

        # Phase 5: Saving model
        jobs[job_id]['status'] = 'SAVING_MODEL'
        jobs[job_id]['progress'] = 98
        time.sleep(2)

        # Create a mock model file
        output_dir = f"training_output/{job_id}"
        os.makedirs(output_dir, exist_ok=True)

        # Create a mock model archive
        model_name = student_model_id.replace('/', '_') if not os.path.isdir(student_model_id) else "local_model"
        archive_path = f"{output_dir}/{model_name}-finetuned.zip"

        # Create a simple zip with demo content
        with zipfile.ZipFile(archive_path, 'w') as zipf:
            # Add a demo model info file
            info_content = f"""# SmartTrain Demo Model

**Model**: {student_model_id}
**Optimization Method**: {optimization_method}
**Teacher Model**: {teacher_model_id or 'None'}
**Training Status**: Completed (Demo Mode)

This is a demonstration file. In production, this would contain:
- Optimized model weights
- Configuration files
- Training logs
- Performance metrics

## Demo Results:
- Final Training Loss: 0.85
- Optimization: {optimization_method.upper()}
- Training Time: ~20 seconds (simulated)
"""
            zipf.writestr("model_info.md", info_content)
            zipf.writestr("config.json", '{"demo": true, "optimization": "' + optimization_method + '"}')

        jobs[job_id]['status'] = 'COMPLETED'
        jobs[job_id]['progress'] = 100
        jobs[job_id]['result'] = f"✨ Model optimization completed successfully using {optimization_method.upper()}!"
        jobs[job_id]['download_path'] = archive_path

        print(f"[DEMO] Job {job_id} completed successfully!")

    except Exception as e:
        print(f"[DEMO] Error in job {job_id}: {e}")
        jobs[job_id]['status'] = 'FAILED'
        jobs[job_id]['result'] = f"Demo error: {str(e)}"
    finally:
        # Clean up uploaded files
        if os.path.exists(dataset_path):
            os.remove(dataset_path)

@app.get("/api/options")
async def get_options():
    return JSONResponse(content={
        "student_models": STUDENT_MODELS,
        "teacher_models": TEACHER_MODELS,
        "methods": OPTIMIZATION_METHODS
    })

@app.get("/api/recommend")
async def get_recommendation(model_id: str):
    if model_id not in STUDENT_MODELS.values():
        raise HTTPException(status_code=400, detail="Invalid model ID.")
    return JSONResponse(content={"recommended_method": recommend_method(model_id)})

@app.post("/api/start-training")
async def start_training(
        background_tasks: BackgroundTasks,
        student_model_id: str = Form(...),
        optimization_method: str = Form(...),
        dataset_file: UploadFile = File(...),
        teacher_model_id: str = Form(None),
        model_upload_file: UploadFile = File(None)
):
    job_id = str(uuid.uuid4())
    os.makedirs("temp_uploads", exist_ok=True)

    final_student_model_id = student_model_id
    if student_model_id == "local_upload":
        if not model_upload_file:
            raise HTTPException(status_code=400, detail="Model upload selected, but no file provided.")

        upload_dir = Path("temp_uploads") / job_id
        upload_dir.mkdir(exist_ok=True)
        zip_path = upload_dir / model_upload_file.filename

        with zip_path.open("wb") as buffer:
            shutil.copyfileobj(model_upload_file.file, buffer)

        final_student_model_id = "Uploaded Custom Model"

    # Save dataset file
    dataset_path = Path("temp_uploads") / f"{job_id}_{dataset_file.filename}"
    with dataset_path.open("wb") as buffer:
        shutil.copyfileobj(dataset_file.file, buffer)

    jobs[job_id] = {
        "status": "QUEUED",
        "progress": 0,
        "model_name": final_student_model_id,
        "result": None
    }

    # Start background simulation
    background_tasks.add_task(
        simulate_training,
        job_id,
        final_student_model_id,
        str(dataset_path),
        optimization_method,
        teacher_model_id
    )

    return JSONResponse(content={"job_id": job_id}, status_code=202)

@app.get("/api/job-status/{job_id}")
async def get_job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(content=job)

@app.get("/api/download-model/{job_id}")
async def download_model(job_id: str):
    job = jobs.get(job_id)
    if not job or 'download_path' not in job:
        raise HTTPException(status_code=404, detail="Downloadable model not found.")

    file_path = job['download_path']
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Model archive file not found.")

    return FileResponse(
        path=file_path,
        filename=os.path.basename(file_path),
        media_type='application/zip'
    )

# Demo info endpoint
@app.get("/api/demo-info")
async def demo_info():
    return JSONResponse(content={
        "mode": "demo",
        "message": "This is a demonstration version of SmartTrain",
        "features": [
            "✅ Full UI workflow demonstration",
            "✅ Simulated model training with progress tracking",
            "✅ Multiple optimization methods showcase",
            "✅ File upload and download functionality",
            "⚠️ No actual ML training (simulated results)",
            "⚠️ Generated demo model files"
        ]
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)