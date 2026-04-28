# Marketing A/B Testing: Conversion Prediction

Inspired by a LinkedIn newsletter analysis, this project takes a different 
approach using machine learning instead of SQL.

## Problem Statement
A real marketing experiment where 588,101 users were shown either a paid 
advertisement or a neutral public service announcement (PSA). The goal is 
to predict whether a user will convert (make a purchase) based on their 
ad exposure patterns.

## Dataset
- Source: [Kaggle — Marketing A/B Testing](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing)
- 588,101 rows, 7 columns
- Target variable: `converted` (True/False)

## Tools & Libraries
- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression)
- Matplotlib, Seaborn

## Key Findings
- Ads outperform PSA — 2.55% vs 1.79% conversion rate
- Class imbalance problem — only 2.52% of users converted
- Baseline model: 97% accuracy but only 1% recall on converters
- Balanced model: recall jumped to 69% after handling class imbalance
- Monday and 15:00-16:00 are peak conversion windows

## How to Run
1. Clone this repository
2. Download the dataset from Kaggle link above
3. Place `marketing_AB.csv` in the same folder as the notebook
4. Run `marketing_ab_testing.ipynb` top to bottom
