import asyncio
import uuid
import os
import shutil
from pathlib import Path
import zipfile
import torch
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from .evaluation import ModelEvaluator

# --- Application Setup ---
app = FastAPI(title="SmartTrain API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs = {}

# --- NEW: Restored Student/Teacher Model Lists ---
STUDENT_MODELS = {
    "Upload Your Own Model": "local_upload",
    "TinyLlama-1.1B": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "DistilGPT-2": "distilgpt2",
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


# --- END NEW ---

def recommend_method(model_id: str):
    if "distilgpt2" in model_id.lower(): return "kd"
    if "1b" in model_id.lower() or model_id == "local_upload": return "qlora"
    return "lora"


# --- NEW: Custom Trainer for Knowledge Distillation ---
# --- FIXED: Custom Trainer for Knowledge Distillation ---
class DistillationTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, temperature=2.0, alpha=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.alpha = alpha
        if self.teacher_model:
            self.teacher_model.to(self.args.device)
            self.teacher_model.eval()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Robust compute_loss method that handles None values and edge cases
        """
        # Ensure labels are present for loss computation
        if 'labels' not in inputs:
            # Create labels from input_ids for causal LM
            inputs['labels'] = inputs['input_ids'].clone()
        
        student_outputs = model(**inputs)
        student_loss = student_outputs.loss
        
        # Handle case where student_loss is None
        if student_loss is None:
            print("Warning: Student loss is None, falling back to manual computation")
            # Manually compute loss if not provided
            if hasattr(student_outputs, 'logits') and 'labels' in inputs:
                shift_logits = student_outputs.logits[..., :-1, :].contiguous()
                shift_labels = inputs['labels'][..., 1:].contiguous()
                loss_fct = torch.nn.CrossEntropyLoss()
                student_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            else:
                raise ValueError("Cannot compute student loss - no loss in outputs and cannot compute manually")
        
        # If no teacher model, just return student loss
        if not self.teacher_model: 
            return (student_loss, student_outputs) if return_outputs else student_loss
        
        # Compute teacher logits
        try:
            with torch.no_grad():
                teacher_outputs = self.teacher_model(**inputs)
                teacher_logits = teacher_outputs.logits
        except Exception as e:
            print(f"Warning: Teacher model forward pass failed: {e}, using only student loss")
            return (student_loss, student_outputs) if return_outputs else student_loss
        
        student_logits = student_outputs.logits
        
        # Ensure logits have the same shape
        if teacher_logits.shape != student_logits.shape:
            print(f"Warning: Logits shape mismatch - Teacher: {teacher_logits.shape}, Student: {student_logits.shape}")
            # If vocab sizes are different, we can't do distillation
            if teacher_logits.shape[-1] != student_logits.shape[-1]:
                print("Cannot perform distillation due to vocab size mismatch, using only student loss")
                return (student_loss, student_outputs) if return_outputs else student_loss
        
        # Compute distillation loss using KL divergence
        try:
            distillation_loss = F.kl_div(
                F.log_softmax(student_logits / self.temperature, dim=-1),
                F.softmax(teacher_logits / self.temperature, dim=-1),
                reduction='batchmean'
            ) * (self.temperature ** 2)
            
            # Ensure distillation_loss is not None or NaN
            if distillation_loss is None or torch.isnan(distillation_loss):
                print("Warning: Distillation loss is None or NaN, using only student loss")
                return (student_loss, student_outputs) if return_outputs else student_loss
            
            # Combine losses
            combined_loss = (1. - self.alpha) * student_loss + self.alpha * distillation_loss
            
            # Final safety check
            if combined_loss is None or torch.isnan(combined_loss):
                print("Warning: Combined loss is None or NaN, falling back to student loss")
                combined_loss = student_loss
                
        except Exception as e:
            print(f"Warning: Error computing distillation loss: {e}, using only student loss")
            combined_loss = student_loss
        
        return (combined_loss, student_outputs) if return_outputs else combined_loss


# --- END NEW ---

class ProgressCallback(TrainerCallback):
    def __init__(self, job_id):
        self.job_id = job_id
        self.total_steps = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.total_steps = state.max_steps
        jobs[self.job_id]['status'] = 'TRAINING'

    def on_step_end(self, args, state, control, **kwargs):
        if self.total_steps > 0:
            progress = round((state.global_step / self.total_steps) * 100, 2)
            jobs[self.job_id]['progress'] = progress
            if state.log_history and 'loss' in state.log_history[-1]:
                loss = state.log_history[-1]['loss']
                print(
                    f"Job {self.job_id} | Step {state.global_step}/{self.total_steps} | Progress: {progress}% | Loss: {loss:.4f}")


def run_real_training(job_id: str, student_model_id: str, dataset_path: str, optimization_method: str,
                      teacher_model_id: str = None):
    os.environ['CURL_CA_BUNDLE'] = ''
    temp_paths_to_clean = [dataset_path]
    if os.path.isdir(student_model_id): temp_paths_to_clean.append(student_model_id)

    try:
        jobs[job_id]['status'] = 'INITIALIZING'
        tokenizer = AutoTokenizer.from_pretrained(student_model_id, trust_remote_code=True)
        if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

        jobs[job_id]['status'] = 'LOADING_MODELS'
        student_model_kwargs = {}
        if optimization_method == "qlora":
            bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                            bnb_4bit_compute_dtype=torch.bfloat16)
            student_model_kwargs['quantization_config'] = bnb_config
            student_model_kwargs['device_map'] = "auto"

        student_model = AutoModelForCausalLM.from_pretrained(student_model_id, trust_remote_code=True,
                                                             **student_model_kwargs)

        teacher_model = None
        if optimization_method == "kd":
            if not teacher_model_id: raise ValueError("Knowledge Distillation requires a teacher model.")
            print(f"[{job_id}] Loading teacher model: {teacher_model_id}")
            teacher_model = AutoModelForCausalLM.from_pretrained(teacher_model_id)

        if optimization_method == "moe":
            lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, bias="none", task_type="CAUSAL_LM")
        elif optimization_method == "grpo":
            lora_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.1, bias="none", task_type="CAUSAL_LM")
        else:
            lora_config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")

        student_model = get_peft_model(student_model, lora_config)
        student_model.print_trainable_parameters()

        jobs[job_id]['status'] = 'PROCESSING_DATASET'
        data = load_dataset("csv", data_files=dataset_path)

        
        def tokenize(examples):
            """Improved tokenization function that properly handles labels"""
            text = [q + " " + a for q, a in zip(examples['question'], examples['answer'])]
            
            # Tokenize the text
            tokenized = tokenizer(
                text, 
                truncation=True, 
                padding="max_length", 
                max_length=128,
                return_tensors=None  # Return lists, not tensors
            )
            
            # For causal language modeling, labels should be the same as input_ids
            tokenized['labels'] = tokenized['input_ids'].copy()
            
            return tokenized

        tokenized_datasets = data.map(tokenize, batched=True, remove_columns=data["train"].column_names)

        output_dir = f"training_output/{job_id}"
        training_args = TrainingArguments(
            output_dir=output_dir, num_train_epochs=1, per_device_train_batch_size=1,
            gradient_accumulation_steps=4, logging_steps=1, report_to="none"
        )

        TrainerClass = DistillationTrainer if optimization_method == "kd" else Trainer
        trainer_kwargs = {"teacher_model": teacher_model} if optimization_method == "kd" else {}

        trainer = TrainerClass(
            model=student_model, args=training_args, train_dataset=tokenized_datasets["train"],
            callbacks=[ProgressCallback(job_id=job_id)], **trainer_kwargs
        )

        trainer.train()

        jobs[job_id]['status'] = 'SAVING_MODEL'
        final_model_path = os.path.join(output_dir, "final_model")
        trainer.save_model(final_model_path)

        model_name = student_model_id.replace('/', '_') if not os.path.isdir(student_model_id) else "local_model"
        archive_path = shutil.make_archive(f"{output_dir}/{model_name}-finetuned", 'zip', final_model_path)

        jobs[job_id]['status'] = 'COMPLETED'
        jobs[job_id]['result'] = "Model optimized successfully!"
        jobs[job_id]['download_path'] = archive_path

    except Exception as e:
        print(f"FATAL ERROR for job {job_id}: {e}")
        jobs[job_id]['status'] = 'FAILED'
        jobs[job_id]['result'] = f"An error occurred: {str(e)}"
    finally:
        print(f"[{job_id}] Cleaning up temporary files.")
        for path in temp_paths_to_clean:
            if os.path.exists(path):
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)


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
        if not model_upload_file: raise HTTPException(status_code=400,
                                                      detail="Model upload selected, but no file provided.")
        upload_dir = Path("temp_uploads") / job_id
        upload_dir.mkdir(exist_ok=True)
        zip_path = upload_dir / model_upload_file.filename
        with zip_path.open("wb") as buffer:
            shutil.copyfileobj(model_upload_file.file, buffer)
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(upload_dir)
            os.remove(zip_path)
            final_student_model_id = str(upload_dir)
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="Uploaded model is not a valid zip file.")

    dataset_path = Path("temp_uploads") / f"{job_id}_{dataset_file.filename}"
    with dataset_path.open("wb") as buffer:
        shutil.copyfileobj(dataset_file.file, buffer)

    jobs[job_id] = {"status": "QUEUED", "progress": 0, "model_name": final_student_model_id, "result": None}
    background_tasks.add_task(run_real_training, job_id, final_student_model_id, str(dataset_path), optimization_method,
                              teacher_model_id)
    return JSONResponse(content={"job_id": job_id}, status_code=202)


@app.get("/api/job-status/{job_id}")
async def get_job_status(job_id: str):
    job = jobs.get(job_id)
    if not job: raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(content=job)


@app.get("/api/download-model/{job_id}")
async def download_model(job_id: str):
    job = jobs.get(job_id)
    if not job or 'download_path' not in job: raise HTTPException(status_code=404,
                                                                  detail="Downloadable model not found.")
    file_path = job['download_path']
    if not os.path.exists(file_path): raise HTTPException(status_code=404, detail="Model archive file not found.")
    return FileResponse(path=file_path, filename=os.path.basename(file_path), media_type='application/zip')


def run_model_evaluation(job_id: str, student_model_id: str, dataset_path: str):
    """Run model evaluation in background with proper encoding handling"""
    try:
        print(f"[EVAL] Starting evaluation for job {job_id}")
        jobs[job_id]['eval_status'] = 'RUNNING'
        jobs[job_id]['eval_progress'] = 10

        # Find the optimized model path
        output_dir = f"training_output/{job_id}"
        final_model_path = os.path.join(output_dir, "final_model")

        if not os.path.exists(final_model_path):
            raise FileNotFoundError("Optimized model not found")

        # Create evaluator
        evaluator = ModelEvaluator(student_model_id, dataset_path)
        jobs[job_id]['eval_progress'] = 30

        # Run comprehensive evaluation
        print(f"[EVAL] Running evaluation...")
        results = evaluator.comprehensive_evaluation(final_model_path)
        jobs[job_id]['eval_progress'] = 80

        # Generate summary
        summary = evaluator.generate_evaluation_summary(results)
        jobs[job_id]['eval_progress'] = 90

        # Save evaluation results with proper encoding
        eval_results_path = os.path.join(output_dir, "evaluation_results.json")
        eval_summary_path = os.path.join(output_dir, "evaluation_summary.md")

        # Save JSON results
        with open(eval_results_path, 'w', encoding='utf-8') as f:
            import json
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Save markdown summary with UTF-8 encoding
        with open(eval_summary_path, 'w', encoding='utf-8') as f:
            f.write(summary)

        jobs[job_id]['eval_status'] = 'COMPLETED'
        jobs[job_id]['eval_progress'] = 100
        jobs[job_id]['eval_results'] = results
        jobs[job_id]['eval_summary'] = summary
        jobs[job_id]['eval_results_path'] = eval_results_path

        print(f"[EVAL] Evaluation completed for job {job_id}")

    except Exception as e:
        print(f"[EVAL] Error in evaluation for job {job_id}: {e}")
        jobs[job_id]['eval_status'] = 'FAILED'
        jobs[job_id]['eval_error'] = str(e)


@app.post("/api/start-evaluation/{job_id}")
async def start_evaluation(job_id: str, background_tasks: BackgroundTasks):
    """Start model evaluation for a completed training job"""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job['status'] != 'COMPLETED':
        raise HTTPException(status_code=400, detail="Training must be completed before evaluation")

    if job.get('eval_status') == 'RUNNING':
        raise HTTPException(status_code=400, detail="Evaluation already in progress")

    # Initialize evaluation status
    jobs[job_id]['eval_status'] = 'QUEUED'
    jobs[job_id]['eval_progress'] = 0

    # Get the original model and dataset info
    student_model_id = job.get('model_name', 'distilgpt2')

    # Find dataset path (look for uploaded dataset)
    temp_files = [f for f in os.listdir("temp_uploads") if f.startswith(job_id)]
    dataset_path = None
    if temp_files:
        dataset_path = os.path.join("temp_uploads", temp_files[0])

    # Start evaluation in background
    background_tasks.add_task(run_model_evaluation, job_id, student_model_id, dataset_path)

    return JSONResponse(content={"message": "Evaluation started", "job_id": job_id})


@app.get("/api/evaluation-status/{job_id}")
async def get_evaluation_status(job_id: str):
    """Get evaluation status and results"""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    eval_data = {
        "eval_status": job.get('eval_status', 'NOT_STARTED'),
        "eval_progress": job.get('eval_progress', 0),
        "eval_error": job.get('eval_error'),
        "eval_results": job.get('eval_results'),
        "eval_summary": job.get('eval_summary')
    }

    return JSONResponse(content=eval_data)


@app.get("/api/download-evaluation/{job_id}")
async def download_evaluation_results(job_id: str):
    """Download evaluation results as JSON file"""
    job = jobs.get(job_id)
    if not job or 'eval_results_path' not in job:
        raise HTTPException(status_code=404, detail="Evaluation results not found")

    eval_path = job['eval_results_path']
    if not os.path.exists(eval_path):
        raise HTTPException(status_code=404, detail="Evaluation file not found")

    return FileResponse(
        path=eval_path,
        filename=f"evaluation_results_{job_id}.json",
        media_type='application/json'
    )

