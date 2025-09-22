#!/usr/bin/env python3
"""
Lightweight Demo Launcher for SmartTrain
Starts demo version without heavy ML dependencies
"""

import subprocess
import time
import threading
import sys
import os
from pathlib import Path

def run_demo_backend():
    """Start the demo FastAPI backend server"""
    print("🚀 Starting Demo Backend Server...")
    os.chdir("backend")
    try:
        # Use the demo version that doesn't require ML libraries
        subprocess.run([
            sys.executable, "-c",
            """
import sys
sys.path.append('.')
from app.main_demo import app
import uvicorn
uvicorn.run(app, host='127.0.0.1', port=8000, reload=False)
"""
        ])
    except KeyboardInterrupt:
        print("\n🛑 Demo backend server stopped")

def run_frontend():
    """Start the React frontend server"""
    print("🎨 Starting Frontend Server...")
    time.sleep(3)  # Give backend time to start

    frontend_dir = Path("frontend/frontend")
    if not frontend_dir.exists():
        print("❌ Frontend directory not found!")
        return

    original_dir = os.getcwd()
    os.chdir(frontend_dir)

    # Check if node_modules exists, if not install dependencies
    if not Path("node_modules").exists():
        print("📦 Installing frontend dependencies...")
        try:
            subprocess.run(["npm", "install"], check=True)
        except subprocess.CalledProcessError:
            print("❌ Failed to install frontend dependencies")
            print("Please ensure Node.js and npm are installed")
            return
        except FileNotFoundError:
            print("❌ npm not found! Please install Node.js from https://nodejs.org/")
            return

    try:
        subprocess.run(["npm", "start"])
    except KeyboardInterrupt:
        print("\n🛑 Frontend server stopped")
    finally:
        os.chdir(original_dir)

def check_basic_requirements():
    """Check if basic requirements are met"""
    print("🔍 Checking requirements...")

    # Check Python
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        return False
    print(f"✅ Python {sys.version.split()[0]}")

    # Check if fastapi is available (basic check)
    try:
        import fastapi
        print("✅ FastAPI available")
    except ImportError:
        print("⚠️ FastAPI not installed (will try to use basic HTTP server)")

    # Check Node.js
    try:
        result = subprocess.run(['node', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Node.js {result.stdout.strip()}")
        else:
            print("❌ Node.js not working properly")
            return False
    except FileNotFoundError:
        print("❌ Node.js not found. Please install from https://nodejs.org/")
        return False

    return True

def main():
    print("=== SmartTrain Lightweight Demo ===")
    print("This demo version works without heavy ML dependencies!")
    print()

    if not check_basic_requirements():
        print("\n❌ Requirements not met. Please install missing components.")
        return

    print("\n🎯 Demo Features:")
    print("- Full UI workflow demonstration")
    print("- Simulated model training with progress tracking")
    print("- File upload/download functionality")
    print("- Multiple optimization methods showcase")
    print()
    print("🔄 Starting servers...")
    print("- Backend (Demo): http://localhost:8000")
    print("- Frontend: http://localhost:3000")
    print("\nPress Ctrl+C to stop both servers\n")

    # Start backend in a separate thread
    backend_thread = threading.Thread(target=run_demo_backend, daemon=True)
    backend_thread.start()

    try:
        # Start frontend in main thread
        run_frontend()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down demo...")
        sys.exit(0)

if __name__ == "__main__":
    main()