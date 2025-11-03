# PowerShell Commands for Emotion Detection Setup

## Step 1: Create and Activate Virtual Environment
```powershell
# Create a new virtual environment
python -m venv venv

# Activate the virtual environment
.\venv\Scripts\Activate

# If you get a security error, you might need to run:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Step 2: Install Required Packages
```powershell
# Update pip to latest version
python -m pip install --upgrade pip

# Install all required packages
pip install tensorflow>=2.0.0
pip install opencv-python>=4.0.0
pip install numpy>=1.19.2
pip install keras>=2.13.1
pip install h5py>=3.1.0

# Alternatively, install all at once using requirements.txt
pip install -r requirements.txt
```

## Step 3: Run the Program
```powershell
# Run the emotion detection program
python test.py
```

## Helpful Additional Commands

### Check Installed Packages
```powershell
# List all installed packages
pip list

# Check specific package versions
pip show tensorflow
pip show opencv-python
pip show keras
```

### Deactivate Virtual Environment
```powershell
# When you're done, deactivate the virtual environment
deactivate
```

### Troubleshooting Commands
```powershell
# Check Python version
python --version

# Check pip version
pip --version

# Check if webcam is accessible (should open webcam feed)
python -c "import cv2; cap = cv2.VideoCapture(0); ret, frame = cap.read(); cv2.imshow('test', frame); cv2.waitKey(3000); cap.release(); cv2.destroyAllWindows()"
```

## Notes:
- Run all commands in PowerShell
- Make sure you're in the project directory
- Keep the virtual environment activated while running the program
- Press 'q' to quit the emotion detection program