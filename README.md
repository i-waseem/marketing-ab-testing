# Marketing A/B Testing: Conversion Prediction

Inspired by a LinkedIn newsletter analysis, this project takes a different 
approach using machine learning instead of SQL.

## Problem Statement
Binary classification is a type of supervised machine learning where the model predicts one of two outcomes. That could be 1 or 0, True or False, Yes or No.

In this dataset, the goal is to figure out if showing users an advertisement instead of a neutral public service announcement actually leads to a conversion. A conversion just means the user buys the product. The target variable is `converted`, where True means they bought and False means they didn’t.

The features used for this prediction include:

* which group the user was in (ad or PSA)
* how many ads they saw
* which day of the week they saw the most ads
* what time of day they were most exposed

This matters because if the model can predict who is likely to convert, the marketing team can spend money more wisely. Instead of showing ads to everyone, they can focus on people who are more likely to buy and avoid wasting budget on people who won’t.


## Dataset
- Source: [Kaggle — Marketing A/B Testing](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing)
- 588,101 rows, 7 columns
- Target variable: `converted` (True/False)

## Approach
The dataset was first explored to understand its structure, including checking for missing values, class distribution, and feature types. There were no missing values, but there was a clear class imbalance, with only 2.52% of users actually converting.

Before modelling, the categorical features were encoded. The test group was binary encoded, where ad = 1 and psa = 0. The most ads day feature was one hot encoded into 7 separate columns. The features were also scaled using StandardScaler so that larger values, like total ads, do not dominate the model.

Logistic Regression was chosen because it is designed for binary classification. It uses the sigmoid function to output a probability of conversion for each user.

Two models were trained. One baseline model and one with class weights using class_weight = 'balanced' to handle the imbalance.

The models were evaluated using Precision, Recall, and F1 Score instead of accuracy, since accuracy can be misleading when the data is imbalanced.

## Tools & Libraries
- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression)
- Matplotlib, Seaborn

## Key Findings
Ads clearly perform better than public service announcements. The ad group had a conversion rate of 2.55% compared to 1.79% for the PSA group, which is about a 43% relative increase.

The baseline Logistic Regression model showed 97% accuracy but only 1% recall for converters. That basically means it looked good on paper but failed to actually identify buyers. This shows why accuracy is not reliable when the dataset is imbalanced. After applying class_weight = 'balanced', recall increased to 69%, meaning the model now correctly identifies most potential buyers.

Looking at behaviour patterns, conversion rates are highest on Mondays and lowest on Saturdays. In terms of time of day, the strongest conversion periods are 15:00 to 16:00 and 20:00 to 21:00. Mid afternoon and early evening seem to be when users are more likely to buy. These time slots are the best opportunities for the marketing team to focus their ad spend.

## Limitations
The dataset is quite limited in terms of features. There is no demographic data like age, gender, location, or device type. That restricts how well the model can predict and makes deeper segmentation or clustering difficult.

The groups are also heavily imbalanced. Around 96% of users saw ads, while only 4% saw the PSA. Even though class_weight = 'balanced' helps during modelling, the imbalance in the raw data means comparisons between groups should be taken carefully.

Also, correlation does not mean causation. Users who saw more ads had higher conversion rates, but that does not prove the ads caused the conversions. It is possible that users who were already likely to buy ended up seeing more ads anyway.

Finally, even the balanced model still misses 31% of converters. There is room to improve. Trying models like Random Forest or Decision Trees could help increase recall further.


## How to Run
1. Clone this repository
2. Download the dataset from Kaggle link above
3. Place `marketing_AB.csv` in the same folder as the notebook
4. Run `marketing_ab_testing.ipynb` top to bottom
