# 🧠 Customer Churn Prediction - Telco Dataset

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-3.6-red)](https://optuna.org/)

---

## 📌 Project Overview

This project predicts **customer churn** for a telecommunications company using the IBM Telco Customer Churn dataset.  
The primary goal is to **identify customers at risk of canceling their services**, enabling proactive retention strategies.

**Key Objectives:**
- Preprocess and clean real-world data
- Build and compare multiple machine learning models
- Optimize hyperparameters using Optuna
- Evaluate models with a focus on **Recall** (to capture as many churners as possible)

---

## 📊 Results Summary

The table below shows the performance of all models on the test set:

| Model | Accuracy | Precision (Churn) | Recall (Churn) | F1 (Churn) | Time (s) | CV Recall |
|-------|----------|-------------------|----------------|------------|----------|-----------|
| Logistic Regression | 0.7882 | 0.6226 | **0.5160** | 0.5643 | 0.0458 | 0.5625 |
| Random Forest | 0.7868 | 0.6312 | 0.4759 | 0.5427 | 0.1885 | 0.5184 |
| Decision Tree | 0.7584 | 0.5541 | 0.4652 | 0.5058 | 0.0102 | 0.5398 |
| XGBoost | **0.7932** | 0.6407 | 0.5053 | 0.5650 | 0.1004 | 0.5344 |

> **Best model for churn detection (by Recall):** Logistic Regression (0.5160)  
> **Best model for overall accuracy:** XGBoost (0.7932)  
> **Fastest model:** Decision Tree (0.01s)

### Comparison Chart
![Model Comparison](model_comparison.png)

## 📊 Feature Importance Analysis

To understand which factors most strongly influence customer churn, we analyzed feature importance using the **Random Forest** model. The top 15 features are shown below:

![Feature Importance](feature_importance.png)

### Key Insights:
- **Tenure** (months the customer has been with the company) is the most important predictor — longer-tenured customers are less likely to churn.
- **MonthlyCharges** and **TotalCharges** are also highly influential, indicating that pricing plays a major role in churn decisions.
- **Contract type** (e.g., month-to-month vs. one-year) is another critical factor, suggesting that customers on short-term contracts are more likely to leave.
- Features related to **online security** and **tech support** show moderate importance, highlighting the value of customer support services.

These insights can guide business strategies:
- Offer loyalty rewards or discounts to long-term customers.
- Provide incentives for customers to switch from month-to-month to annual contracts.
- Improve customer support and security features to reduce churn.
---

## 🗂️ Project Structure

```
churn-prediction/
│
├── src/
│   ├── __init__.py              # Package initializer
│   ├── data_loader.py           # Load & clean data
│   ├── preprocessor.py          # Train/test split & scaling
│   ├── models.py                # Model definitions & Optuna optimization
│   ├── evaluator.py             # Model evaluation & comparison
│   └── visualizer.py            # Plot comparison charts
│
├── main.py                      # Main entry point
├── requirements.txt             # Dependencies
├── model_comparison.png         # Output chart
├── .gitignore                   # Ignored files
└── README.md                    # Documentation
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/AliAziziDH/churn-prediction.git
cd churn-prediction
```

### 2. Create a virtual environment (recommended)
```bash
python3 -m venv venv
source venv/bin/activate   # On macOS/Linux
# venv\Scripts\activate    # On Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the pipeline
```bash
python main.py
```
## Interpretation of Results

- **Recall (Churn):** The most important metric here. Logistic Regression captures **51.6%** of actual churners, meaning we can proactively target about half of at-risk customers.
- **Accuracy:** XGBoost performs best overall with **79.3%** accuracy, but it's slightly behind Logistic Regression in churn recall.
- **Speed:** Decision Tree is the fastest (0.01s), making it suitable for real-time applications.

### Business Impact

If the company has 10,000 customers and 26% churn rate (~2,600 churners):
- Logistic Regression would identify ~1,340 of them (51.6%).
- Even a small improvement in Recall can save millions in lost revenue.

---

## Suggested Improvements

1. **Feature Engineering**  
   - Create new features like `TotalCharges / tenure`
   - Bin `tenure` into customer segments (new, medium, long-term)

2. **Threshold Tuning**  
   Lower the decision threshold from `0.5` to `0.4` to increase Recall (at the cost of Precision).

3. **Try Advanced Models**  
   - LightGBM, CatBoost
   - Simple Neural Networks (MLP)

4. **Cross-Validation**  
   Use `cv=10` for more robust performance estimates.

---

## Technologies Used

- **Python 3.12**
- **pandas, numpy** – Data processing
- **scikit-learn** – Modeling & evaluation
- **Optuna** – Hyperparameter optimization
- **matplotlib** – Visualization
- **XGBoost** – Gradient boosting

---

## Author

**Ali Azizi**  
[GitHub](https://github.com/AliAziziDH)  
[LinkedIn](https://linkedin.com/in/your-profile)

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
