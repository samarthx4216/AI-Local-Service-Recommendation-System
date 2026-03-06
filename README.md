# 🔧 AI-Powered Local Service Recommendation System

> A complete Data Science portfolio project combining Machine Learning and Deep Learning to recommend the best local service providers.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This system recommends local service providers (electricians, plumbers, mechanics, carpenters) by ranking them using:

- **Machine Learning** — Random Forest / Gradient Boosting via scikit-learn
- **Deep Learning** — Multi-layer neural network via TensorFlow / Keras
- **Interactive Web App** — Built with Streamlit

---

## 🗂️ Folder Structure

```
ai_local_service_recommender/
│
├── data/
│   └── workers.csv               # Synthetic dataset (auto-generated)
│
├── models/
│   ├── rf_pipeline.joblib        # Trained Random Forest pipeline
│   ├── feature_meta.joblib       # Feature column metadata
│   ├── dl_model.keras            # Trained Keras model
│   ├── dl_scaler.joblib          # Feature scaler for DL
│   ├── dl_label_encoder.joblib   # Label encoder for DL
│   └── dl_training_history.png   # Training loss/MAE chart
│
├── notebooks/
│   └── 01_EDA.ipynb              # Exploratory Data Analysis
│
├── utils/
│   ├── __init__.py
│   └── helpers.py                # Shared utility functions
│
├── generate_dataset.py           # Step 1 – generate synthetic data
├── train_model.py                # Step 2 – train ML model
├── train_deep_model.py           # Step 3 – train DL model
├── app.py                        # Step 4 – run Streamlit app
├── requirements.txt
└── README.md
```

---

## ⚙️ Features

| Feature | Detail |
|---|---|
| Service types | Electrician, Plumber, Mechanic, Carpenter |
| Workers | 500 synthetic records |
| ML model | Random Forest (300 trees) |
| DL model | 3-layer MLP with BatchNorm + Dropout |
| Suitability score | Composite of rating, experience, jobs, price, distance |
| App UI | Sidebar filters → Top 3 worker cards + full ranking table |
| Model comparison | Side-by-side RF vs DL scores with Plotly chart |

---

## 🚀 How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/ai-local-service-recommender.git
cd ai-local-service-recommender
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the Dataset

```bash
python generate_dataset.py
```

This creates `data/workers.csv` with 500 synthetic worker records.

### 5. Train the Machine Learning Model

```bash
python train_model.py
```

Trains Ridge, Gradient Boosting, and Random Forest models; saves the best one to `models/rf_pipeline.joblib`.

### 6. Train the Deep Learning Model

```bash
python train_deep_model.py
```

Trains a Keras neural network with early stopping; saves to `models/dl_model.keras`.

### 7. Launch the Streamlit App

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📤 How to Upload to GitHub

### Step-by-step

```bash
# 1. Initialise git (skip if already cloned)
git init

# 2. Add a .gitignore to exclude large model files and environments
cat > .gitignore << EOF
venv/
__pycache__/
*.pyc
.DS_Store
models/*.keras
models/*.joblib
EOF

# 3. Stage all files
git add .

# 4. Commit
git commit -m "feat: initial commit — AI Local Service Recommender"

# 5. Create a new repo on GitHub at https://github.com/new
#    Then link it:
git remote add origin https://github.com/<your-username>/ai-local-service-recommender.git

# 6. Push
git branch -M main
git push -u origin main
```

> 💡 **Tip:** If your trained models are < 100 MB you can include them. Otherwise add them to `.gitignore` and document the training steps (already done above).

---

## 📊 Model Performance (example)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Ridge Regression | ~3.8 | ~5.1 | ~0.82 |
| Gradient Boosting | ~1.2 | ~1.8 | ~0.98 |
| **Random Forest** | **~0.9** | **~1.4** | **~0.99** |
| Neural Network | ~1.5 | ~2.1 | ~0.97 |

*(Results are reproducible with `random_state=42`)*

---

## 🧠 How the AI Scoring Works

```
Suitability Score = 
    (rating / 5)          × 40   # quality signal (40%)
  + (experience / 30)     × 25   # expertise (25%)
  + (completed_jobs / 500)× 15   # track record (15%)
  - (price / 150)         × 10   # affordability (10%)
  - (distance / 50)       × 10   # proximity (10%)
  + availability_bonus    × 5    # bonus for being available
```

The ML and DL models learn this relationship from the data.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas / numpy** — data manipulation
- **scikit-learn** — ML preprocessing & models
- **TensorFlow / Keras** — deep learning
- **joblib** — model serialisation
- **Streamlit** — web UI
- **Plotly** — interactive charts
- **Matplotlib / Seaborn** — training plots & EDA

---

## 📜 License

MIT — free to use, modify and distribute.

---

*Built as a Data Science portfolio project.*
