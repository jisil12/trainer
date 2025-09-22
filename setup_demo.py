#!/usr/bin/env python3
"""
Setup script for SmartTrain demo
This will check dependencies and provide setup instructions
"""

import sys
import subprocess
import os
from pathlib import Path

def check_python():
    print(f"✓ Python {sys.version}")
    return True

def check_pip():
    try:
        import pip
        print("✓ pip is available")
        return True
    except ImportError:
        print("✗ pip not found")
        return False

def check_dependencies():
    deps = ['torch', 'transformers', 'fastapi', 'uvicorn', 'datasets', 'peft', 'accelerate']
    missing = []

    for dep in deps:
        try:
            __import__(dep)
            print(f"✓ {dep}")
        except ImportError:
            print(f"✗ {dep} (missing)")
            missing.append(dep)

    return missing

def check_node():
    try:
        result = subprocess.run(['node', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ Node.js {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        pass

    print("✗ Node.js not found")
    return False

def check_npm():
    try:
        result = subprocess.run(['npm', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ npm {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        pass

    print("✗ npm not found")
    return False

def main():
    print("=== SmartTrain Demo Setup Check ===\n")

    print("1. Checking Python environment:")
    check_python()
    has_pip = check_pip()

    print("\n2. Checking Python dependencies:")
    missing_deps = check_dependencies()

    print("\n3. Checking Node.js environment:")
    has_node = check_node()
    has_npm = check_npm()

    print("\n=== Setup Instructions ===")

    if missing_deps:
        print("\n📦 Install missing Python dependencies:")
        print("Run: pip install " + " ".join(missing_deps))
        print("Or: pip install -r backend/requirements.txt")

    if not has_node or not has_npm:
        print("\n🟡 Node.js/npm needed for frontend:")
        print("Install from: https://nodejs.org/")

    # Check if demo files exist
    demo_file = Path("demo_dataset.csv")
    if demo_file.exists():
        print(f"\n✓ Demo dataset found: {demo_file}")
    else:
        print("\n✗ Demo dataset missing")

    # Check backend structure
    backend_dir = Path("backend")
    if backend_dir.exists() and (backend_dir / "app" / "main.py").exists():
        print("✓ Backend structure looks good")
    else:
        print("✗ Backend structure incomplete")

    # Check frontend structure
    frontend_dir = Path("frontend/frontend")
    if frontend_dir.exists() and (frontend_dir / "src" / "App.js").exists():
        print("✓ Frontend structure looks good")
    else:
        print("✗ Frontend structure incomplete")

    print("\n=== Next Steps ===")
    print("1. Install missing dependencies (see above)")
    print("2. Run: python start_demo.py")
    print("   This will start both backend and frontend")
    print("3. Open http://localhost:3000 in your browser")
    print("4. Upload demo_dataset.csv and try training!")

if __name__ == "__main__":
    main()