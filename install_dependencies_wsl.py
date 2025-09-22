#!/usr/bin/env python3
"""
WSL-Compatible Dependency Installer for SmartTrain
Handles externally-managed-environment restrictions
"""

import subprocess
import sys
import os
from pathlib import Path

def check_and_create_venv():
    """Create virtual environment with error handling"""
    print("🔧 Setting up Python virtual environment...")

    venv_path = Path(".venv")

    # Remove existing broken venv if it exists
    if venv_path.exists():
        print("🗑️ Removing existing virtual environment...")
        try:
            if os.name == 'nt':
                subprocess.run(["rmdir", "/s", "/q", ".venv"], shell=True, check=False)
            else:
                subprocess.run(["rm", "-rf", ".venv"], check=False)
        except Exception as e:
            print(f"Warning: Could not remove existing venv: {e}")

    # Create fresh virtual environment
    try:
        print("Creating new virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
        print("✓ Virtual environment created successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        print("Trying alternative method...")

        # Try with --system-site-packages flag
        try:
            subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", ".venv"], check=True)
            print("✓ Virtual environment created with system packages")
            return True
        except subprocess.CalledProcessError as e2:
            print(f"❌ Alternative method also failed: {e2}")
            return False

def get_venv_paths():
    """Get the correct paths for virtual environment"""
    if os.name == 'nt':  # Windows
        python_path = Path(".venv/Scripts/python.exe")
        pip_path = Path(".venv/Scripts/pip.exe")
        activate_path = Path(".venv/Scripts/activate.bat")
    else:  # Unix-like (Linux, macOS, WSL)
        python_path = Path(".venv/bin/python")
        pip_path = Path(".venv/bin/pip")
        activate_path = Path(".venv/bin/activate")

    return python_path, pip_path, activate_path

def install_packages():
    """Install all required packages"""
    print("📦 Installing Python packages...")

    python_path, pip_path, activate_path = get_venv_paths()

    if not python_path.exists():
        print(f"❌ Virtual environment Python not found at {python_path}")
        return False

    # Core packages in order of dependency
    package_groups = [
        ["pip", "setuptools", "wheel"],  # Update core tools first
        ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"],  # PyTorch CPU version
        ["transformers", "datasets", "accelerate"],  # HuggingFace stack
        ["peft", "bitsandbytes"],  # Training optimization
        ["fastapi", "uvicorn[standard]", "python-multipart"],  # Web framework
        ["pandas", "numpy"]  # Data handling
    ]

    for group in package_groups:
        print(f"Installing: {' '.join(group)}")
        try:
            cmd = [str(python_path), "-m", "pip", "install"] + group
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"✓ Installed: {' '.join(group)}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {' '.join(group)}: {e}")
            print(f"Error output: {e.stderr}")

            # For PyTorch, try alternative
            if "torch" in group:
                print("Trying CPU-only PyTorch...")
                try:
                    cmd = [str(python_path), "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cpu"]
                    subprocess.run(cmd, check=True)
                    print("✓ Installed PyTorch (CPU)")
                except subprocess.CalledProcessError:
                    print("❌ PyTorch installation failed")
                    return False
            else:
                return False

    return True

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

def test_installation():
    """Test if key packages can be imported"""
    print("🧪 Testing installation...")

    python_path, _, _ = get_venv_paths()

    test_imports = [
        "import torch; print(f'PyTorch: {torch.__version__}')",
        "import transformers; print(f'Transformers: {transformers.__version__}')",
        "import fastapi; print('FastAPI: OK')",
        "import peft; print('PEFT: OK')"
    ]

    for test in test_imports:
        try:
            result = subprocess.run([str(python_path), "-c", test],
                                  check=True, capture_output=True, text=True)
            print(f"✓ {result.stdout.strip()}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Import test failed: {test}")
            print(f"Error: {e.stderr}")
            return False

    return True

def create_activation_script():
    """Create easy activation script"""
    print("📝 Creating activation helper...")

    python_path, pip_path, activate_path = get_venv_paths()

    # Create activation script
    if os.name == 'nt':
        script_content = f"""@echo off
echo Activating SmartTrain environment...
call {activate_path}
echo ✓ Environment activated
echo Python: {python_path}
echo Run: python start_demo.py
"""
        script_path = "activate_smarttrain.bat"
    else:
        script_content = f"""#!/bin/bash
echo "Activating SmartTrain environment..."
source {activate_path}
echo "✓ Environment activated"
echo "Python: {python_path}"
echo "Run: python start_demo.py"
bash
"""
        script_path = "activate_smarttrain.sh"

    with open(script_path, 'w') as f:
        f.write(script_content)

    if not os.name == 'nt':
        os.chmod(script_path, 0o755)

    print(f"✓ Created {script_path}")

def main():
    print("=== SmartTrain WSL-Compatible Installer ===")
    print("This installer handles WSL's externally-managed-environment restrictions\n")

    success = True

    # Step 1: Create virtual environment
    if not check_and_create_venv():
        success = False

    # Step 2: Install Python packages
    if success and not install_packages():
        success = False

    # Step 3: Install frontend dependencies
    if success and not install_frontend_deps():
        success = False

    # Step 4: Test installation
    if success and not test_installation():
        success = False

    # Step 5: Create activation helper
    if success:
        create_activation_script()

    print("\n" + "="*60)
    if success:
        print("🎉 Installation completed successfully!")
        print("\nNext steps:")
        print("1. Run: python start_demo.py")
        print("   OR")
        if os.name == 'nt':
            print("1. Run: activate_smarttrain.bat")
        else:
            print("1. Run: ./activate_smarttrain.sh")
            print("2. Then: python start_demo.py")
        print("\n3. Open http://localhost:3000 in your browser")
        print("4. Upload demo_dataset.csv and start training!")
    else:
        print("❌ Installation encountered errors.")
        print("\nTroubleshooting:")
        print("1. Make sure you have Python 3.8+ installed")
        print("2. Try running: python3 -m pip install --user torch")
        print("3. Or use the simple demo: python start_simple_demo.py")

if __name__ == "__main__":
    main()