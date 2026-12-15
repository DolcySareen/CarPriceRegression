# Used Car Price Prediction | Machine Learning Regression

A machine learning project that predicts the market price of used cars using vehicle characteristics and geographical information. The project uses a **Random Forest Regressor** to learn patterns from historical used-car sales data and estimate prices for previously unseen vehicles.

---

## Project Overview

The goal of this project is to develop a regression model capable of accurately predicting used car prices based on historical sales data.

Used car prices depend on several factors, including the vehicle's manufacturing year, mileage, manufacturer, model, and location. By analyzing these features, the model aims to identify relationships between vehicle characteristics and selling prices.

The project was developed as part of a machine learning regression assignment and evaluated using a local validation dataset and a Kaggle competition.

### Objectives

- Explore and understand the used car dataset.
- Identify relationships between vehicle features and selling prices.
- Perform data preprocessing and feature engineering.
- Train a Random Forest regression model.
- Evaluate predictive performance using regression metrics.
- Generate predictions for unseen test data.
- Assess model performance using Kaggle submissions.

---

## Dataset Description

The dataset contains information about used vehicles, including their characteristics and geographical location.

| Feature | Description |
|---|---|
| `Id` | Unique identifier for each vehicle |
| `Price` | Selling price of the vehicle (target variable) |
| `Year` | Year the vehicle was manufactured |
| `Mileage` | Total distance driven by the vehicle |
| `Make` | Vehicle manufacturer |
| `Model` | Vehicle model |
| `City` | City where the vehicle was sold |
| `State` | State where the vehicle was sold |

**Target variable:** `Price`

The objective is to predict the selling price using the remaining relevant features.

---

## Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset, identify unusual observations, and investigate factors influencing used car prices.

The analysis focused on:

- Understanding the distribution of vehicle prices.
- Examining mileage and manufacturing year distributions.
- Identifying potential outliers.
- Exploring relationships between vehicle characteristics and prices.
- Investigating price variations across manufacturers, models, cities, and states.

### Key Observations

- Vehicle prices have a wide distribution, ranging from approximately $1,500 to $499,500.
- Mileage varies considerably, with some vehicles having exceptionally high recorded mileage.
- The dataset contains vehicles of different manufacturing years, price categories, and manufacturers.
- Vehicle age and mileage are important factors associated with depreciation.
- Prices also vary considerably depending on the manufacturer, model, and geographical location.

---

## Data Preprocessing and Feature Engineering

Data preprocessing and feature engineering were important steps in preparing the dataset for regression modelling.

The following features were used in the final model:

| Feature | Description |
|---|---|
| Year | Vehicle manufacturing year |
| Mileage | Distance driven |
| Make | Vehicle manufacturer |
| Make Mean Price | Average vehicle price associated with the manufacturer |
| Model Mean Price | Average vehicle price associated with the model |
| State Mean Price | Average vehicle price associated with the state |
| City Mean Price | Average vehicle price associated with the city |

### Mean Price Encoding

Mean price features were introduced to capture differences in vehicle prices across manufacturers, models, and geographical locations.

These features provide additional information about the historical price patterns associated with each category.

**Important:** For a leakage-free evaluation, target-derived mean prices should be calculated using training data only. When performing cross-validation, these encodings should be generated within each training fold, preferably using out-of-fold encoding.

### Outlier Analysis

The dataset contained extreme values in both vehicle prices and mileage.

Experiments were conducted with outlier removal. Although removing outliers improved some local validation results, the resulting Kaggle performance was significantly worse.

Consequently, the final approach retained the outliers to better preserve the original distribution of the training data and avoid excluding potentially relevant observations.

---

## Model Development

### Random Forest Regressor

The final model selected for this project was the **Random Forest Regressor**, a supervised machine learning algorithm designed for regression problems.

Random Forest works by combining predictions from multiple decision trees to produce a final prediction.

It was selected because it:

- Captures nonlinear relationships between features.
- Handles complex interactions between vehicle characteristics.
- Can model relationships between categorical information and numerical variables after appropriate encoding.
- Is relatively robust to noise and extreme observations.
- Does not require features to have a linear relationship with the target variable.

The model was trained using the engineered features to predict vehicle prices.

### Model Evaluation Metrics

The model was evaluated using the following metrics:

**Root Mean Squared Error (RMSE)**

Measures the typical magnitude of prediction errors, with larger errors receiving greater penalties.

**Coefficient of Determination (R²)**

Measures the proportion of variation in the target variable explained by the model.

A higher R² indicates a better fit, while a lower RMSE indicates more accurate predictions.

---

## Model Performance

### Local Validation Results

| Metric | Result |
|---|---:|
| Root Mean Squared Error (RMSE) | 3,955 |
| R² Score | 0.91 |
| Average Vehicle Price | Approximately $21,458 |

### Interpretation

**RMSE = 3,955**

The model achieved an RMSE of approximately $3,955, indicating the magnitude of prediction errors in the validation dataset.

Considering the average vehicle price was approximately $21,458, the model demonstrated promising predictive performance.

**R² = 0.91**

The R² score of 0.91 indicates that the model explains approximately 91% of the variation in vehicle prices in the evaluated dataset.

This suggests that the selected features capture substantial information about used car prices.

---

## Kaggle Competition Results

The trained model was also evaluated through submissions to the Kaggle competition.

| Evaluation | RMSE |
|---|---:|
| Local validation | 3,955 |
| Kaggle leaderboard | 2,772 |

The Kaggle submission achieved a reported RMSE of approximately **2,772** on the evaluated leaderboard portion.

This result was encouraging and demonstrated that the model could produce competitive predictions on unseen competition data.

However, Kaggle leaderboard results can vary depending on the composition of the evaluated test subset. Therefore, the leaderboard score should not be interpreted as a guarantee of performance on the entire test dataset.

---

## Results and Conclusion

The Random Forest Regressor demonstrated promising performance in predicting used car prices.

The combination of vehicle characteristics and engineered mean-price features helped the model capture important relationships between vehicle specifications, manufacturers, models, and geographical location.

The main findings of the project were:

1. Vehicle manufacturing year and mileage provide important information for estimating depreciation.
2. Manufacturer and model information help capture differences in vehicle market values.
3. Geographical features provide additional information about regional price variations.
4. Outlier removal improved certain local validation results but did not translate into better Kaggle performance.
5. The Random Forest model achieved an R² score of 0.91 and a local validation RMSE of 3,955.

Overall, the project demonstrates how supervised machine learning and feature engineering can be applied to a real-world regression problem.

### Future Improvements

Several improvements could potentially increase predictive accuracy:

- Hyperparameter optimization using GridSearchCV or RandomizedSearchCV.
- Experimenting with Gradient Boosting, XGBoost, LightGBM, and CatBoost.
- More systematic handling of missing values and extreme observations.
- Leakage-free target encoding and cross-validation.
- Additional feature engineering, including vehicle age.
- Comparing multiple models using consistent validation strategies.
- Analyzing feature importance and model interpretability.

---

## Technologies and Libraries

The project uses the Python machine learning ecosystem.

- **Python** – Programming language.
- **Jupyter Notebook** – Interactive development and documentation.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical computations.
- **Matplotlib / Seaborn** – Data visualization.
- **Scikit-learn** – Machine learning and model evaluation.
- **Random Forest Regressor** – Final regression algorithm.

---

## Repository Contents

The repository contains the project documentation and associated project files.

The Jupyter Notebook contains the implementation, data analysis, feature engineering, model training, and evaluation.

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/DolcySareen/CarPriceRegression.git
```

### 2. Navigate to the project directory

```bash
cd CarPriceRegression
```

### 3. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the analysis

Open the project's Jupyter Notebook and execute the cells sequentially.

**Note:** The original dataset must be available in the location expected by the notebook. Dataset files may not be included in the repository.

---

## Author

**Dolcy Sareen**

GitHub: [@DolcySareen](https://github.com/DolcySareen)

Project Repository: [CarPriceRegression](https://github.com/DolcySareen/CarPriceRegression)

---

## Acknowledgements

This project was developed as part of an academic machine learning assignment involving used car price prediction and Kaggle competition participation.

The project provided practical experience in exploratory data analysis, feature engineering, regression modelling, model evaluation, and predicting outcomes on unseen data.

---

*If you find this project interesting, feel free to explore the repository!*
