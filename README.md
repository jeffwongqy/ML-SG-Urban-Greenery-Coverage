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

## 3. Feature Selection Using Statistical Methods
Statistical methods were applied to identify meaningful relationships between the independent variables and greenery coverage percentage.

Using statistical tests before model training helps reduce unnecessary features, improve model interpretability, and provide statistical evidence of whether a relationship exists between a predictor and the target variable.

Two statistical methods were used:
#### 1. Pearson Correlation Test

Pearson correlation was used to measure the strength and direction of the linear relationship between numerical independent variables and greenery coverage percentage.

The correlation coefficient (r) indicates the strength and direction of the relationship, while the p-value determines whether the observed relationship is statistically significant.

#### 2. One-Way ANOVA Test
One-way ANOVA was used to examine whether greenery coverage percentage differed significantly across the different planning areas.

This test was appropriate because planning area is a categorical variable containing multiple groups.

A significance level of 5% (p-value < 0.05) was applied. Features with p-values below 0.05 were considered statistically significant.

### 3.1 Statistical Feature Selection Results





### 3.2 Interpretation of Feature Selection
Based on the statistical results, five numerical features demonstrated statistically significant relationships with greenery coverage percentage.
- Building Density: A negative correlation indicates that areas with higher building density tend to have lower greenery coverage.
- Population Density: A weak negative correlation suggests that areas with higher population density may have slightly lower greenery coverage.
- Number of Parks: A strong positive correlation indicates that areas with more parks generally have higher greenery coverage.
- Nearby Park Area: A positive correlation suggests that larger nearby park areas are associated with greater greenery coverage.
- Road Density: A negative correlation indicates that areas with higher road density tend to have lower greenery coverage.
- Planning area and land area were excluded because their p-values exceeded the 0.05 significance threshold.

Although distance to the nearest park was not statistically significant, it was retained in the dataset according to the implemented code. Therefore, the final dataset contained six independent variables for model training.
