#!/usr/bin/env python3
"""
Ultra-simple demo launcher - guaranteed to work with just Python + Node.js
"""

import subprocess
import time
import threading
import sys
import os
from pathlib import Path

def run_simple_backend():
    """Start the simple demo backend"""
    print("🚀 Starting Simple Demo Backend...")
    try:
        subprocess.run([sys.executable, "backend/app/simple_demo.py"])
    except KeyboardInterrupt:
        print("\n🛑 Backend stopped")

def run_frontend():
    """Start the React frontend"""
    print("🎨 Starting Frontend...")
    time.sleep(3)  # Give backend time to start

    frontend_dir = Path("frontend/frontend")
    if not frontend_dir.exists():
        print("❌ Frontend directory not found!")
        return

    original_dir = os.getcwd()
    os.chdir(frontend_dir)

    try:
        # Install dependencies if needed
        if not Path("node_modules").exists():
            print("📦 Installing frontend dependencies...")
            subprocess.run(["npm", "install"], check=True)

        # Start the frontend
        subprocess.run(["npm", "start"])
    except KeyboardInterrupt:
        print("\n🛑 Frontend stopped")
    except subprocess.CalledProcessError as e:
        print(f"❌ Frontend error: {e}")
    except FileNotFoundError:
        print("❌ npm not found! Install Node.js from https://nodejs.org/")
    finally:
        os.chdir(original_dir)

def main():
    print("=== SmartTrain Simple Demo ===")
    print("✨ No ML dependencies required!")
    print("🔧 Uses only Python standard library + React")
    print()
    print("🌐 Will start:")
    print("- Backend: http://localhost:8000 (Python HTTP server)")
    print("- Frontend: http://localhost:3000 (React)")
    print()
    print("🎯 Demo features:")
    print("- Complete UI workflow")
    print("- Simulated training with progress")
    print("- All API endpoints working")
    print()

    # Check basic requirements
    print("🔍 Checking requirements...")
    print(f"✅ Python {sys.version.split()[0]}")

    try:
        result = subprocess.run(['node', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Node.js {result.stdout.strip()}")
        else:
            print("❌ Node.js issue")
            return
    except FileNotFoundError:
        print("❌ Node.js not found")
        print("Please install from https://nodejs.org/")
        return

    print("\n🚀 Starting servers...")
    print("Press Ctrl+C to stop\n")

    # Start backend in background thread
    backend_thread = threading.Thread(target=run_simple_backend, daemon=True)
    backend_thread.start()

    try:
        # Run frontend in main thread
        run_frontend()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")

if __name__ == "__main__":
    main()