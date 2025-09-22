#!/usr/bin/env python3
"""
Dependency installer for SmartTrain demo
Creates virtual environment and installs all required packages
"""

import subprocess
import sys
import os
from pathlib import Path

def create_venv():
    """Create virtual environment"""
    print("🔧 Creating virtual environment...")
    venv_path = Path(".venv")

    if venv_path.exists():
        print("✓ Virtual environment already exists")
        return True

    try:
        subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
        print("✓ Virtual environment created")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False

def install_pip_packages():
    """Install Python packages in virtual environment"""
    print("📦 Installing Python packages...")

    # Determine the correct python/pip paths for different systems
    if os.name == 'nt':  # Windows
        python_path = Path(".venv/Scripts/python.exe")
        pip_path = Path(".venv/Scripts/pip.exe")
    else:  # Unix-like (Linux, macOS)
        python_path = Path(".venv/bin/python")
        pip_path = Path(".venv/bin/pip")

    if not python_path.exists():
        print(f"❌ Virtual environment Python not found at {python_path}")
        return False

    # Packages to install
    packages = [
        "fastapi",
        "uvicorn[standard]",
        "python-multipart",
        "torch",
        "transformers",
        "datasets",
        "peft",
        "accelerate",
        "bitsandbytes"
    ]

    try:
        # Upgrade pip first
        subprocess.run([str(python_path), "-m", "pip", "install", "--upgrade", "pip"], check=True)

        # Install packages one by one for better error handling
        for package in packages:
            print(f"  Installing {package}...")
            subprocess.run([str(python_path), "-m", "pip", "install", package], check=True)

        print("✓ All Python packages installed successfully")
        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def install_frontend_deps():
    """Install frontend dependencies"""
    print("🎨 Installing frontend dependencies...")

    frontend_dir = Path("frontend/frontend")
    if not frontend_dir.exists():
        print("❌ Frontend directory not found!")
        return False

    try:
        subprocess.run(["npm", "install"], cwd=frontend_dir, check=True)
        print("✓ Frontend dependencies installed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install frontend dependencies: {e}")
        return False
    except FileNotFoundError:
        print("❌ npm not found! Please install Node.js from https://nodejs.org/")
        return False

def main():
    print("=== SmartTrain Dependency Installer ===\n")

    success = True

    # Step 1: Create virtual environment
    if not create_venv():
        success = False

    # Step 2: Install Python packages
    if success and not install_pip_packages():
        success = False

    # Step 3: Install frontend dependencies
    if success and not install_frontend_deps():
        success = False

    print("\n" + "="*50)
    if success:
        print("🎉 All dependencies installed successfully!")
        print("\nNext steps:")
        print("1. Run: python start_demo.py")
        print("2. Open http://localhost:3000 in your browser")
        print("3. Upload demo_dataset.csv and start training!")
    else:
        print("❌ Some dependencies failed to install.")
        print("Please check the errors above and try again.")

if __name__ == "__main__":
    main()