# Handwritten Digit Recognizer (Class 12 CBSE AI Project)

A Streamlit web application that recognizes handwritten digits from 0 to 9 using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## SDG connection

**SDG 4 — Quality Education.** This project demonstrates how AI can be used as an educational tool to explore pattern recognition and machine learning. It is a learning demonstration, not an official educational assessment system.

## Features

- Draw a digit on an on-screen canvas with adjustable brush thickness.
- Predict a digit from 0 to 9 using a trained CNN.
- Automatically trains and caches `digit_model.keras` on first run if the file is not already uploaded.
- Inspect the centered 28×28 preprocessed input image fed into the model.
- Display the top prediction's confidence and probabilities for all digits.

## Files

- `app.py` — Streamlit application, image preprocessing, and automatic model fallback training.
- `train_model.py` — standalone script to pre-train and save `digit_model.keras`.
- `requirements.txt` — flexible Python dependencies compatible with Streamlit Community Cloud.
- `README.md` — setup and deployment instructions.

## Run locally

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload `app.py`, `train_model.py`, `requirements.txt`, and `README.md` to your GitHub repository.
2. In Streamlit Community Cloud, click **Reboot app** (or deploy from your repo with main file `app.py`).
3. On the very first visit, the app will train and save `digit_model.keras` automatically if it isn't in the repo.
