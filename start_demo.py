#!/usr/bin/env python3
"""
Demo startup script for SmartTrain
Starts both backend and frontend servers
"""

import subprocess
import time
import threading
import sys
import os
from pathlib import Path

def run_backend():
    """Start the FastAPI backend server"""
    print("🚀 Starting Backend Server...")
    os.chdir("backend")
    try:
        # Try uvicorn directly
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "app.main:app",
            "--reload",
            "--host", "127.0.0.1",
            "--port", "8000"
        ])
    except KeyboardInterrupt:
        print("\n🛑 Backend server stopped")

def run_frontend():
    """Start the React frontend server"""
    print("🎨 Starting Frontend Server...")
    time.sleep(5)  # Give backend time to start

    frontend_dir = Path("frontend/frontend")
    if not frontend_dir.exists():
        print("❌ Frontend directory not found!")
        return

    os.chdir(frontend_dir)

    # Check if node_modules exists, if not install dependencies
    if not Path("node_modules").exists():
        print("📦 Installing frontend dependencies...")
        subprocess.run(["npm", "install"])

    try:
        subprocess.run(["npm", "start"])
    except KeyboardInterrupt:
        print("\n🛑 Frontend server stopped")

def main():
    print("=== SmartTrain Demo Launcher ===")
    print("This will start:")
    print("- Backend API server on http://localhost:8000")
    print("- Frontend React app on http://localhost:3000")
    print("\nPress Ctrl+C to stop both servers\n")

    # Start backend in a separate thread
    backend_thread = threading.Thread(target=run_backend, daemon=True)
    backend_thread.start()

    try:
        # Start frontend in main thread
        run_frontend()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down demo...")
        sys.exit(0)

if __name__ == "__main__":
    main()