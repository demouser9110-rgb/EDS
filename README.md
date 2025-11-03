# PyPower Project - Emotion Detection using AI

Real-time emotion detection using computer vision and deep learning. This project can detect five different emotions: Angry, Happy, Neutral, Sad, and Surprise in real-time using your webcam.

## Features
- Real-time emotion detection from webcam feed
- Detects 5 different emotions with confidence levels
- Built using TensorFlow/Keras and OpenCV
- Easy to use and set up

## Installation

1. Clone this repository or download all files
2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Make sure your webcam is connected and working
2. Run the emotion detection script:
```bash
python test.py
```
3. Press 'q' to quit the application

## Training Your Own Model

- Download the dataset from Kaggle: [Facial Expression Recognition Challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)
- Use `train.py` to train your own model
- You can experiment with different pre-trained models
- Modify the number of classes according to your needs

## Files Included
- `test.py`: Main application file for real-time emotion detection
- `train.py`: Script for training your own model
- `Emotion_Detection.h5`: Pre-trained emotion detection model
- `haarcascade_frontalface_default.xml`: Face detection cascade classifier
- `requirements.txt`: List of required Python packages

## Requirements
- Python 3.7 or higher
- Webcam
- Required packages listed in requirements.txt

## Troubleshooting
1. Ensure all requirements are installed correctly
2. Check if your webcam is properly connected
3. Ensure good lighting conditions for better detection
4. Try running the script with administrator privileges if webcam access is denied



## Note
The emotion detection works best with:
- Good lighting conditions
- Clear view of the face
- Face directly facing the camera


