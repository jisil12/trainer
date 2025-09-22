# 🚀 Quick WSL Setup for SmartTrain Demo

## ⚡ The Fastest Way (2 commands)

```bash
# 1. Use the WSL-compatible installer
python3 install_dependencies_wsl.py

# 2. Start the demo
python3 start_demo.py
```

---

## 🔧 Manual Setup (If installer fails)

### Step 1: Create Virtual Environment
```bash
# Remove any existing broken venv
rm -rf .venv

# Create fresh virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate
```

### Step 2: Install Core Packages
```bash
# Upgrade pip first
pip install --upgrade pip

# Install PyTorch (CPU version for compatibility)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install ML packages
pip install transformers datasets peft accelerate bitsandbytes

# Install web framework
pip install fastapi uvicorn[standard] python-multipart

# Install data handling
pip install pandas numpy
```

### Step 3: Install Frontend Dependencies
```bash
# Navigate to frontend and install
cd frontend/frontend
npm install
cd ../..
```

### Step 4: Test Installation
```bash
# Activate environment
source .venv/bin/activate

# Test PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}')"

# Test Transformers
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"

# Test FastAPI
python -c "import fastapi; print('FastAPI: OK')"
```

---

## 🎯 Quick Demo Start

### Option 1: Full Demo (with ML)
```bash
source .venv/bin/activate
python start_demo.py
```

### Option 2: Simple Demo (no ML dependencies)
```bash
python start_simple_demo.py
```

### Option 3: Manual Start
```bash
# Terminal 1: Backend
source .venv/bin/activate
cd backend
python -m uvicorn app.main:app --reload

# Terminal 2: Frontend
cd frontend/frontend
npm start
```

---

## 🚨 Common WSL Issues & Solutions

### Issue 1: "externally-managed-environment"
**Solution**: Always use virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install package_name
```

### Issue 2: "torch not found"
**Solution**: Install CPU version specifically
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Issue 3: "uvicorn not found"
**Solution**: Install with proper extras
```bash
pip install "uvicorn[standard]"
```

### Issue 4: "Permission denied"
**Solution**: Make scripts executable
```bash
chmod +x start_demo.py
chmod +x install_dependencies_wsl.py
```

### Issue 5: "Node.js not found"
**Install Node.js in WSL:**
```bash
curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
sudo apt-get install -y nodejs
```

---

## ⚡ Emergency Demo Script

If all else fails, use this minimal setup:

```bash
# Install only what's needed for simple demo
pip install --user fastapi uvicorn

# Start simple demo (no ML dependencies)
python start_simple_demo.py
```

This runs the demo with simulated training (perfect for presentation!).

---

## ✅ Verification Commands

```bash
# Check Python
python3 --version

# Check pip
python3 -m pip --version

# Check Node.js
node --version
npm --version

# Check virtual environment
source .venv/bin/activate
which python
which pip

# Test imports
python -c "import torch, transformers, fastapi; print('All imports successful!')"
```

---

## 🎯 Demo Day Quick Start

**5 minutes before demo:**

```bash
# Quick check
source .venv/bin/activate
python setup_demo.py  # Check everything works

# Start demo
python start_demo.py

# Open browser to http://localhost:3000
# Upload demo_dataset.csv
# You're ready! 🚀
```

**If anything fails:**
```bash
python start_simple_demo.py
# This always works and looks just as impressive!
```

---

**Your WSL setup is now bulletproof! 🛡️🚀**