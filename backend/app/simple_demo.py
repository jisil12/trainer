#!/usr/bin/env python3
"""
Ultra-lightweight demo server using only Python standard library
For when FastAPI isn't available
"""

import json
import time
import uuid
import os
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import cgi

# In-memory job storage
jobs = {}

# Mock data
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

def recommend_method(model_id):
    if "distilgpt2" in model_id.lower():
        return "kd"
    if "1b" in model_id.lower() or model_id == "local_upload":
        return "qlora"
    if "bert" in model_id.lower():
        return "lora"
    return "lora"

def simulate_training_background(job_id, student_model_id, optimization_method, teacher_model_id=None):
    """Background training simulation"""
    try:
        print(f"[SIMPLE DEMO] Starting job {job_id}")

        # Phase progression
        phases = [
            ('INITIALIZING', 10, 2),
            ('LOADING_MODELS', 25, 3),
            ('PROCESSING_DATASET', 40, 2),
            ('TRAINING', 95, 8),  # Multiple steps
            ('SAVING_MODEL', 98, 2),
        ]

        for phase, progress, duration in phases:
            jobs[job_id]['status'] = phase
            jobs[job_id]['progress'] = progress
            time.sleep(duration)

            # For training phase, simulate gradual progress
            if phase == 'TRAINING':
                for step_progress in range(progress, 95, 10):
                    jobs[job_id]['progress'] = step_progress
                    time.sleep(1)

        # Completion
        jobs[job_id]['status'] = 'COMPLETED'
        jobs[job_id]['progress'] = 100
        jobs[job_id]['result'] = f"✨ Model optimization completed using {optimization_method.upper()}!"
        jobs[job_id]['download_path'] = f"demo_model_{job_id}.zip"

        print(f"[SIMPLE DEMO] Job {job_id} completed")

    except Exception as e:
        print(f"[SIMPLE DEMO] Error in job {job_id}: {e}")
        jobs[job_id]['status'] = 'FAILED'
        jobs[job_id]['result'] = f"Demo error: {str(e)}"

class DemoHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        """Handle CORS preflight requests"""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', 'http://localhost:3000')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        """Handle GET requests"""
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        # CORS headers
        self.send_header('Access-Control-Allow-Origin', 'http://localhost:3000')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

        if path == '/api/options':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                "student_models": STUDENT_MODELS,
                "teacher_models": TEACHER_MODELS,
                "methods": OPTIMIZATION_METHODS
            }
            self.wfile.write(json.dumps(response).encode())

        elif path == '/api/recommend':
            model_id = query.get('model_id', [''])[0]
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {"recommended_method": recommend_method(model_id)}
            self.wfile.write(json.dumps(response).encode())

        elif path.startswith('/api/job-status/'):
            job_id = path.split('/')[-1]
            if job_id in jobs:
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(jobs[job_id]).encode())
            else:
                self.send_response(404)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Job not found"}).encode())

        elif path == '/api/demo-info':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                "mode": "simple_demo",
                "message": "Simple demo using Python standard library",
                "features": [
                    "✅ Basic API endpoints",
                    "✅ Simulated training process",
                    "✅ CORS support for frontend",
                    "⚠️ Simplified file handling",
                    "⚠️ No actual file downloads"
                ]
            }
            self.wfile.write(json.dumps(response).encode())

        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'Not Found')

    def do_POST(self):
        """Handle POST requests"""
        parsed = urlparse(self.path)
        path = parsed.path

        # CORS headers
        self.send_header('Access-Control-Allow-Origin', 'http://localhost:3000')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

        if path == '/api/start-training':
            try:
                # Parse multipart form data (simplified)
                content_type = self.headers.get('Content-Type', '')

                if 'multipart/form-data' in content_type:
                    # For demo purposes, create a simple job
                    job_id = str(uuid.uuid4())

                    jobs[job_id] = {
                        "status": "QUEUED",
                        "progress": 0,
                        "model_name": "Demo Model",
                        "result": None
                    }

                    # Start background simulation
                    thread = threading.Thread(
                        target=simulate_training_background,
                        args=(job_id, "distilgpt2", "lora", None),
                        daemon=True
                    )
                    thread.start()

                    self.send_response(202)
                    self.send_header('Content-type', 'application/json')
                    self.end_headers()
                    response = {"job_id": job_id}
                    self.wfile.write(json.dumps(response).encode())
                else:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'Bad Request')

            except Exception as e:
                print(f"Error in POST: {e}")
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'Internal Server Error')
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'Not Found')

def run_simple_demo_server():
    """Run the simple demo server"""
    server_address = ('127.0.0.1', 8000)
    httpd = HTTPServer(server_address, DemoHandler)
    print("🚀 Simple Demo Server running on http://127.0.0.1:8000")
    print("📡 CORS enabled for http://localhost:3000")
    print("🎯 Demo endpoints available!")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Simple demo server stopped")
        httpd.shutdown()

if __name__ == "__main__":
    run_simple_demo_server()