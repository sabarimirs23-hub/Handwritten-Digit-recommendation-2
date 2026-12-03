# Handwritten Digit Recognizer (Class 12 CBSE AI Project)

A Streamlit web application that recognizes handwritten digits from 0 to 9 using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## SDG connection

**SDG 4 — Quality Education.** This project demonstrates how AI can be used as an educational tool to explore pattern recognition and machine learning. It is a learning demonstration, not an official educational assessment system.

## Features

- Draw a digit on an on-screen canvas with adjustable brush thickness.
- Predict a digit from 0 to 9 using a trained CNN.
- Inspect the centered 28×28 preprocessed input image fed into the model.
- Display the top prediction's confidence and probabilities for all digits.
- Clear the canvas and try another digit.

## Files

- `app.py` — Streamlit application and image preprocessing.
- `train_model.py` — trains and saves the convolutional neural network.
- `requirements.txt` — Python dependencies.
- `README.md` — setup and deployment instructions.
- `digit_model.keras` — generated trained model file (created by running `python train_model.py`).

## Run locally

Use Python 3.11 for compatibility with the pinned TensorFlow version.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate.bat
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies and train the model:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
```

Start the app:

```bash
streamlit run app.py
```
