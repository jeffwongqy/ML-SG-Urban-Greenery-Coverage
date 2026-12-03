# Singapore Urban Greenery Coverage (Tree-Based Regression Modelling)

<img width="5168" height="3440" alt="sg_greenery" src="https://github.com/user-attachments/assets/8939b0af-1f69-45ef-9187-da7f6b4500e1" />

Live Predictor App: https://ml-sg-urban-greenery-coverage.streamlit.app/


## 1. Introduction

This project aims to develop machine learning regression models to predict urban greenery coverage in different planning areas of Singapore. The dataset contains 500 observations and includes geographical and environmental factors such as building density, population density, distance to the nearest park, number of parks, nearby park area, and road density.

Four tree-based regression algorithms were implemented: Decision Tree, Random Forest, Gradient Boosting, and Extra Trees. Statistical methods were first applied to examine the relationship between the independent variables and the target variable, greenery coverage percentage. The selected features were subsequently used to train and evaluate the four models.

## 2. Objectives
The main objectives of this project are:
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

|Feature | Statistical Method | Test Statistic (r/F) | p-value | Significant? | Selection |
|--------|--------------------|----------------------|---------|--------------|-----------|
|Planning Area | One-Way ANOVA | F = 1.0472 | 0.4039 | No | Not selected |
| Land Area (km²) | Pearson | 0.0321 | 0.4743 | No | Not selected |
| Building Density (%) | Pearson | -0.2472 | < 0.001 | Yes | Selected |
| Population Density (per km²) | Pearson | -0.1026 | 0.0218 | Yes | Selected |
| Distance to Nearest Park (km) | Pearson | -0.0780 | 0.0814 | No | Selected*|
| Number of Parks | Pearson | 0.8698 | < 0.001 | Yes | Selected |
| Nearby Park Area (km²) | Pearson | 0.3891 | < 0.001 | Yes | Selected |
| Road Density (km/ km²) | Pearson | -0.3270 | < 0.001 | Yes | Selected |

**Note:** Although distance to the nearest park was not statistically significant at the 5% level, it was retained in the actual implementation. The code removed only planning_area and land_area_km2 from the dataset.


### 3.2 Interpretation of Feature Selection
Based on the statistical results, five numerical features demonstrated statistically significant relationships with greenery coverage percentage.
- Building Density: A negative correlation indicates that areas with higher building density tend to have lower greenery coverage.
- Population Density: A weak negative correlation suggests that areas with higher population density may have slightly lower greenery coverage.
- Number of Parks: A strong positive correlation indicates that areas with more parks generally have higher greenery coverage.
- Nearby Park Area: A positive correlation suggests that larger nearby park areas are associated with greater greenery coverage.
- Road Density: A negative correlation indicates that areas with higher road density tend to have lower greenery coverage.
- Planning area and land area were excluded because their p-values exceeded the 0.05 significance threshold.

Although distance to the nearest park was not statistically significant, it was retained in the dataset according to the implemented code. Therefore, the final dataset contained six independent variables for model training.


## 4. Train-Test Split

The dataset was divided into training and testing sets using an 80:20 ratio.

| Dataset | Percentage | Number of Observations | Purpose |
|---------|------------|------------------------|---------|
| Training Set | 80% | 400 | Train the regression models and optimise hyperparameters |
| Testing Set | 20% | 100 | Evaluate the final models using unseen data |
| Total | 100% | 500 | Complete dataset |

An 80:20 split was selected to provide sufficient observations for model training while reserving an independent portion of the dataset for performance evaluation.

The 400 training observations allow the models to learn patterns and relationships between the independent variables and greenery coverage percentage. The remaining 100 observations are used to evaluate how accurately the trained models predict unseen data.

The following parameters were applied:
- **test_size = 0.2:** Allocates 20% of the observations to the testing set.
- **shuffle = True:** Randomly shuffles the observations before splitting to reduce ordering bias.
- **random_state = 42:** Ensures reproducibility by maintaining the same train-test split whenever the code is executed.

## 5. Data Standardisation
RobustScaler was used to standardise the independent variables before model training.

The dataset contains numerical features measured using different units and scales. For example, population density is measured in people per square kilometre, while nearby park area is measured in square kilometres.

RobustScaler transforms the features using the median and interquartile range (IQR). This makes the transformation less sensitive to extreme values and potential outliers compared with standardisation methods based on the mean and standard deviation.

The scaler was fitted using the training dataset and subsequently applied to the testing dataset.

This approach prevents data leakage because information from the testing dataset is not used when calculating the scaling parameters.

Although tree-based models generally do not require feature standardisation because their splitting decisions are based on feature thresholds, RobustScaler was retained to maintain a consistent preprocessing pipeline across all four models.



## 6. Model Training and Hyperparameter Optimisation

Four tree-based regression algorithms were trained using GridSearchCV.

Five-fold cross-validation was implemented using KFold to assess model performance across different subsets of the training data.

Each model was evaluated using negative mean squared error (neg_mean_squared_error) as the scoring metric. Since GridSearchCV maximises its scoring value, negative MSE allows the algorithm to identify the parameter combination with the lowest actual MSE.

### 6.1 GridSearchCV Configuration 
The following parameters were used: 

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| cv | 5-fold | Divides the training data into five folds for cross-validation |
| shuffle | True | Randmises the observations before creating the folds |
| random_state | 42 | Ensures reproducible cross-validation splits |
| scoring | neg_mean_squared_error | Selects the parameter combination with the lowest MSE |
| n_jobs | 1 | Uses one processor for model training |
| return_train_score | True | Stores training scores for comparison with validation scores |
| verbose | 3 | Displays detailed information during hyperparameter optimisation |

Five-fold cross-validation helps reduce dependence on a single training-validation split. Each observation is used for validation once and for training in the remaining four folds.

### 6.2 Decision Tree Regressor 
A Decision Tree Regressor predicts the target variable by repeatedly dividing the dataset into smaller groups based on feature values.

It creates a tree-like structure consisting of decision nodes and leaf nodes. Each split aims to reduce prediction errors within the resulting groups.

The following hyperparameters were evaluated: 

| Hyperparameters | Values Tested | Purpose |
|-----------------|---------------|---------|
| max_depth | 3, 5, 10, None | Controls the maximum depth of the decision tree.|
| min_samples_split | 2, 5, 10 | Specifies the minimum number of observations required to split an internal node. |

The best parameters identified were:
- max_depth = None
- min_samples_split = 10

The best cross-validation score was -89.2875, equivalent to an MSE of approximately 89.2875.

### 6.3 Random Forest Regressor 
Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

Each tree is trained using a randomly selected sample of the training data and a subset of available features. The final prediction is obtained by averaging the predictions from all the individual trees.

This approach reduces the variance associated with a single decision tree and generally improves model stability.

| Hyperparameters | Values Tested | Purpose |
|-----------------|---------------|---------|
| max_depth | 5, 10, None | Controls the maximum depth of the decision tree.|
| n_estimators | 5, 10, None | Controls the maximum depth of each tree. |

The best parameters identified were:
- n_estimators = 100
- max_depth = 10

The best cross-validation score was -47.0521, equivalent to an MSE of approximately 47.0521.

### 6.4 Gradient Boosting Regressor 
Gradient Boosting is an ensemble learning algorithm that builds decision trees sequentially.

Each new tree attempts to correct the prediction errors made by the previous trees. By combining these weak learners, the model gradually improves its predictive performance.

The following hyperparameters were evaluated:
| Hyperparameters | Values Tested | Purpose |
|-----------------|---------------|---------|
| n_estimators | 100, 200, 300 | Determines the number of boosting stages or trees|
| learning_rate |0.01, 0.05, 0.1 | Controls the contribution of each newly added tree to the overall prediction. |

The best parameters identified were:
- n_estimators = 200
- learning_rate = 0.1

The best cross-validation score was -42.9228, equivalent to an MSE of approximately 42.9228.

### 6.5 Extra Trees Regressor
Extra Trees, also known as Extremely Randomised Trees, is an ensemble learning algorithm that combines multiple decision trees.

Unlike Random Forest, Extra Trees introduces additional randomness when selecting split thresholds. This helps create more diverse trees and can reduce model variance.

The final prediction is obtained by averaging the predictions from the individual trees.

The following hyperparameters were evaluated:
| Hyperparameters | Values Tested | Purpose |
|-----------------|---------------|---------|
| n_estimators | 100, 200, 300 | Determines the number of trees in the ensemble. |
| max_depth |5, 10, None | Controls the maximum depth of each tree. |

The best parameters identified were:
- n_estimators = 300
- max_depth = None

The best cross-validation score was -36.6636, equivalent to an MSE of approximately 36.6636.

## 7. Model Evaluation 
The four trained models were evaluated using learning curves and four regression evaluation metrics: Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and R-squared (R²).

### 7.1 Learning Curves
Learning curves were generated using different training sample sizes, ranging from 10% to 100% of the available training observations.

The training and validation MSE were calculated using five-fold cross-validation to examine how model performance changes as the number of training observations increases.

The learning curves help identify whether a model is underfitting, overfitting, or benefiting from additional training observations.

<img width="989" height="490" alt="dt" src="https://github.com/user-attachments/assets/c982feaa-eb24-4e48-954f-a3e6c254db6f" />


<img width="989" height="489" alt="rf" src="https://github.com/user-attachments/assets/149a1132-ce6f-4aa6-a39c-670c0455140f" />


<img width="989" height="489" alt="gb" src="https://github.com/user-attachments/assets/504ede53-2720-4d17-9c4c-85ee545373e4" />


<img width="989" height="489" alt="et" src="https://github.com/user-attachments/assets/6b8e5dfe-d130-4626-a032-cffffbd42ee7" />


### 7.2 Model Evaluation Results
The following table presents the actual training and testing results obtained from the notebook.

| Model | Dataset | MAE | MSE | RMSE | R² |
|-------|---------|-----|-----|------|----|
| DT | Training | 2.6673 | 22.3651 | 4.7292 | 0.9706 |
| DT | Testing | 6.1845 | 95.8615 | 9.7909 | 0.8610 |
| RF | Training | 1.6197 | 6.3534 | 2.5206 | 0.9916 |
| RF | Testing | 4.2439 | 41.0231 | 6.4049 | 0.9405 |
| GB | Training | 1.3220 | 3.1339 | 1.7703 | 0.9959 |
| GB | Testing | 4.6635 | 38.5199 | 6.2064 | 0.9441 |
| ET | Training | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| ET | Testing | 3.6885 | 32.2023 | 5.6747 | 0.9533 | 

Extra Trees was selected as the best-performing model because it achieved the lowest testing MSE, RMSE, and MAE, together with the highest testing R².

Its R² value of 0.9533 indicates that the model explains approximately 95.33% of the variation in greenery coverage percentage within the testing dataset.

However, the perfect training performance suggests that its generalisation ability should be investigated further before relying on it for practical predictions.

## 8. Conclusion
This project successfully developed and evaluated four tree-based regression models to predict Singapore's urban greenery coverage percentage.

Statistical feature selection was conducted using Pearson correlation and one-way ANOVA to examine the relationships between the independent variables and the target variable. Five numerical features were found to have statistically significant relationships with greenery coverage percentage. A total of six numerical features were retained in the implemented model.

The dataset was divided into 80% training and 20% testing observations. RobustScaler was applied to standardise the independent variables, while GridSearchCV with five-fold cross-validation was used to optimise the hyperparameters of each regression model.

Based on the testing results, Extra Trees achieved the best overall predictive performance, with an MAE of 3.6885, MSE of 32.2023, RMSE of 5.6747, and R² of 0.9533.

Although Extra Trees demonstrated the strongest testing performance, its zero training error indicates that it may be overfitting the training data. Therefore, its performance should be further investigated using additional validation techniques and a more representative dataset.

Overall, the results demonstrate that ensemble tree-based methods, particularly Extra Trees and Gradient Boosting, can provide strong predictive performance for this regression task.

## References
