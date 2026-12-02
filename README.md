# Singapore Urban Greenery Coverage (Tree-Based Regression Modelling)

<img width="5168" height="3440" alt="sg_greenery" src="https://github.com/user-attachments/assets/8939b0af-1f69-45ef-9187-da7f6b4500e1" />

Live Predictor App: https://ml-sg-urban-greenery-coverage.streamlit.app/


## 1. Introduction

This project aims to develop machine learning regression models to predict urban greenery coverage in different planning areas of Singapore. The dataset contains 500 observations and includes geographical and environmental factors such as building density, population density, distance to the nearest park, number of parks, nearby park area, and road density.

Four tree-based regression algorithms were implemented: Decision Tree, Random Forest, Gradient Boosting, and Extra Trees. Statistical methods were first applied to examine the relationship between the independent variables and the target variable, greenery coverage percentage. The selected features were subsequently used to train and evaluate the four models.

## 2. Objectives
- The main objectives of this project are:
- To identify statistically significant features that may influence Singapore's urban greenery coverage.
- To prepare the dataset through an appropriate train-test split and data standardisation technique.
- To train four tree-based regression models using GridSearchCV for hyperparameter optimisation.
- To evaluate model performance using five-fold cross-validation, learning curves, and regression evaluation metrics.
- To identify the best-performing regression model based on its predictive accuracy and generalisation ability.
