# 🎮 Free Fire Player Detection System

A Machine Learning-based web application that analyzes Free Fire player statistics and classifies players as **Normal** or **Suspicious** using machine learning classification algorithms.

This project explores three classification models: **Random Forest, Support Vector Machine (SVM), and XGBoost**. The application uses a trained Random Forest model integrated with a FastAPI backend and Streamlit frontend to provide player-statistics predictions, probability visualization, and prediction history management.

## 📌 Project Overview

The main objective of this project is to explore how machine learning algorithms can identify unusual patterns in Free Fire player statistics.

Users can enter player statistics and submit them for analysis. The application processes the input through the trained machine learning model and displays the predicted classification along with its estimated probability.

The application also stores previous predictions in an SQLite database, allowing users to view individual prediction details and manage prediction history.

## ✨ Features

- **Player Classification:** Classifies players into Normal and Suspicious categories.
- **Multiple ML Models:** Experiments with Random Forest, SVM, and XGBoost.
- **Prediction Probability:** Displays the model's estimated probability for each classification.
- **Interactive Dashboard:** Provides a modern Streamlit-based user interface.
- **Player Statistics Analysis:** Accepts seven different player-statistics features.
- **Donut Chart Visualization:** Displays Normal and Suspicious prediction probabilities.
- **Prediction History:** Stores and displays previous prediction records.
- **History Management:** View individual prediction details and delete history records.
- **REST API:** Uses FastAPI to handle prediction requests and backend operations.
- **SQLite Database:** Stores prediction history locally.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| ML Algorithms | Random Forest, SVM, XGBoost |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| API Communication | REST API, Requests |
| Data Visualization | Altair |
| Model Storage | Joblib |

## 📊 Player Statistics

The machine learning models use the following seven input features:

| Feature | Description |
|---|---|
| Total match count | Total matches played |
| Booyah count | Total matches won |
| Total kill count | Total kills achieved |
| Total elimination | Total times eliminated |
| Win rate | Percentage of matches won |
| Headshot rate | Percentage of kills achieved through headshots |
| KD ratio | Kill-to-death ratio |

## 🤖 Machine Learning Models

This project explores three machine learning classification algorithms to identify unusual patterns in Free Fire player statistics.

### 1. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting.

### 2. Support Vector Machine (SVM)

SVM is a supervised machine learning algorithm that identifies an optimal decision boundary to separate different classification categories.

### 3. XGBoost Classifier

XGBoost is a gradient boosting algorithm that builds an ensemble of decision trees sequentially to improve predictive performance.

### Model Training Workflow

The machine learning workflow includes:

1. Data collection and preparation.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Duplicate and missing-value handling.
5. Feature selection and target separation.
6. Train-test splitting.
7. Feature scaling where required.
8. Model training using Random Forest, SVM, and XGBoost.
9. Model evaluation and performance comparison.
10. Saving the selected trained model for application integration.

### Prediction Classes

The target variable contains two categories:

- **0 – Normal:** Player statistics classified as normal.
- **1 – Suspicious:** Player statistics classified as suspicious.

### Model Integration

All three algorithms were trained and evaluated during the model experimentation process.

The application currently integrates the trained **Random Forest Classifier** for making predictions through the FastAPI backend.

The SVM and XGBoost models are included in the model experimentation and comparison process.

## 🏗️ Project Architecture

The application follows a three-layer architecture consisting of the frontend, backend, and machine learning model with database storage.

```text
                  USER
                    |
                    v
           STREAMLIT FRONTEND
             (frontend/app.py)
                    |
                    v
             FASTAPI BACKEND
             (backend/main.py)
                    |
              +-----+------+
              |            |
              v            v
        RANDOM FOREST    SQLITE
           MODEL        DATABASE
              |
              v
        PREDICTION RESULT
              |
              v
          STREAMLIT UI
```

## 📁 Project Structure

```text
freefire-player-detection/
│
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── random_forest_model.pkl
│   └── feature_names.pkl
│
├── dataset/
│   └── freefire_player_dataset.csv
│
├── notebooks/
│   └── model_training.ipynb
│
├── screenshots/
│   ├── dashboard.png
│   ├── prediction.png
│   └── history.png
│
├── .gitignore
├── requirements.txt
├── README.md
└── LICENSE
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Visual Studio Code (recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/freefire-player-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd freefire-player-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 🚀 Running the Application

The frontend and backend run separately. Open two terminal windows from the project directory.

### Terminal 1 – Start FastAPI Backend

```bash
uvicorn backend.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

FastAPI Interactive API Documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2 – Start Streamlit Frontend

```bash
python -m streamlit run frontend/app.py
```

Frontend URL:

```text
http://localhost:8501
```

Open the frontend URL in your browser to use the application.

## 🔗 API Endpoints

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend health |
| POST | `/predict` | Predicts player classification |
| GET | `/history` | Retrieves prediction history |
| GET | `/history/{record_id}` | Retrieves an individual prediction |
| DELETE | `/history/{record_id}` | Deletes a prediction record |

## 🖥️ Application Screenshots

Add your actual application screenshots to the `screenshots/` folder.

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Player Prediction

![Prediction](screenshots/prediction.png)

### Prediction History

![History](screenshots/history.png)

## 🗄️ Dataset

The project uses a player-statistics dataset containing the features required for machine learning classification.

The dataset is stored in the `dataset/` directory.

The dataset is synthetic and intended for educational and machine learning experimentation. It does not represent verified real-world cheating behavior.

## 🔮 Future Improvements

- Improve model performance through hyperparameter tuning.
- Compare additional machine learning algorithms.
- Integrate the best-performing model into the application.
- Add more player-statistics features.
- Implement advanced model evaluation and explainability.
- Deploy the application to a cloud platform.
- Explore reliable real-world player-statistics data where available.

## ⚠️ Disclaimer

This project is developed for educational and machine learning experimentation purposes.

The classification results are based on patterns learned from a synthetic dataset. A player classified as suspicious is not necessarily cheating.

The predictions are model estimates and should not be considered proof of cheating or used as the sole basis for disciplinary action.

## 👨‍💻 Author

**Magesh**

B.Tech – Information Technology

Anna University

GitHub: https://github.com/magesh1004

---

⭐ If you find this project interesting, consider giving the repository a star!