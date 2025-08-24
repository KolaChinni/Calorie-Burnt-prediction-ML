# 🔥 Calories Burnt Prediction using Machine Learning  

This repository contains a **Machine Learning project** that predicts the number of calories burnt during exercise using personal and biological features such as **gender, age, height, heart rate, and body temperature**.  

The project compares different ML models and automatically selects the **best-performing one** for predictions.  

---

## 📌 Features  
- Data preprocessing and cleaning  
- Exploratory Data Analysis (EDA) with **Matplotlib & Seaborn**  
- Feature scaling using **StandardScaler**  
- ML Models compared:  
  - Linear Regression  
  - Lasso Regression  
  - Ridge Regression  
  - Random Forest Regressor  
  - Decision Tree Regressor  
  - XGBoost Regressor  
- Model evaluation using **MSE (Mean Squared Error)** & **MAE (Mean Absolute Error)**  
- Interactive calorie prediction based on **user input**  

---

## 📊 Dataset  
The project uses two datasets:  
- `calories.csv` → contains calories burnt information  
- `exercise.csv` → contains biological and exercise-related features  

Both datasets are merged before training the models.  

---

## ⚙️ Installation  

Clone the repository and install dependencies:  

```bash
git clone https://github.com/your-username/calories-prediction-ml.git
cd calories-prediction-ml
pip install -r requirements.txt
