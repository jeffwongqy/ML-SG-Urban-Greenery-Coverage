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
| scoring | neg_mean_squared_error | Selects the [arameter combination with the lowest MSE |
| n_jobs | 1 | Uses one processor for model training |
| return_train_score | True | Stores training scores for comparison with validation scores |
| verbose | 3 | Displays detailed information during hyperparameter optimisation |

Five-fold cross-validation helps reduce dependence on a single training-validation split. Each observation is used for validation once and for training in the remaining four folds.

### 6.2 Decision Tree Regressor 
The following hyperparameters were evaluated: 

| Hyperparameters | Values Tested | Purpose |
|-----------------|---------------|---------|
| max_depth | 3, 5, 10, None | Controls the maximum depth of the decision tree.|
| min_samples_split | 2, 5, 10 | Specifies the minimum number of observations required to split an internal node. |

The best parameters identified were:
- max_depth = None
- min_samples_split = 10

The best cross-validation score was -89.2875, equivalent to an MSE of approximately 89.2875.

