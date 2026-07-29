# 🏦 BankGuard Retention Engine

**BankGuard** is an enterprise-grade, machine-learning-powered analytics platform designed for retail banking branch managers and relationship teams. It shifts customer retention from a reactive process to a proactive strategy.

By analyzing a customer's demographic profile, account balances, credit score, and product engagement, BankGuard instantly generates critical insights to prevent churn and increase lifetime value.

## ✨ Key Features
* **Predictive Churn Modeling:** Utilizes a Random Forest classification model optimized with balanced class weights (`class_weight='balanced'`) to accurately detect high-risk customers despite heavily imbalanced banking datasets.
* **Next Best Product (NBP) Engine:** A targeted, rule-based recommendation algorithm that suggests optimal cross-sell financial products (e.g., Wealth Management, Pre-approved Auto Loans) based on user financial behavior.
* **Batch Processing Mode:** Allows enterprise users to upload large CSV datasets to process thousands of customer risk profiles simultaneously, outputting a downloadable, color-coded risk report.
* **Global Market Ready:** Configured to handle demographic data across multiple international markets (India, USA, UK, UAE, etc.).
* **Fail-Safe Architecture:** Runs entirely in memory, pulling from stable public datasets with an automatic synthetic-data generator fallback if internet sources fail. 

## 🛠️ Tech Stack
* **Frontend/UI:** Streamlit
* **Machine Learning:** Scikit-Learn (Random Forest Classifier)
* **Data Processing:** Pandas, NumPy

## 🚀 How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/BankGuard.git](https://github.com/yourusername/BankGuard.git)
   cd BankGuard
