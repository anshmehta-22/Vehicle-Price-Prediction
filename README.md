# Vehicle Price Prediction — End-to-End Machine Learning Project
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/Numpy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C8CB5?style=for-the-badge&logo=python&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-FE6100?style=for-the-badge&logo=python&logoColor=white)
![Hyperopt](https://img.shields.io/badge/Hyperopt-000000?style=for-the-badge&logo=python&logoColor=white)
![Joblib](https://img.shields.io/badge/Joblib-00A98F?style=for-the-badge&logo=python&logoColor=white)
![Pipeline](https://img.shields.io/badge/Sklearn_Pipeline-0078D4?style=for-the-badge&logo=python&logoColor=white)
![CSV](https://img.shields.io/badge/CSV-2E8B57?style=for-the-badge&logo=files&logoColor=white)


This project builds a complete **Vehicle price prediction pipeline** using a large vehicle listings dataset.  
It covers everything from **data sampling**, **cleaning**, **feature engineering**, **encoding**, **model training**, **hyperparameter tuning**, and **explainability**, ending with a **saved production-ready ML pipeline**.

---

## Project Overview
Vehicle resale datasets are huge, noisy, and contain mixed data types.
This project walks through a full workflow including:

### 1. Large Dataset Sampling

- Efficient chunk-based random sampling (20%) to avoid loading multi-GB CSVs into RAM.

### 2. Data Cleaning

- Dropping irrelevant timestamp columns

- Removing duplicates

- Handling missing values

- Cleaning invalid categories

- Removing outliers using IQR

- Log-transforming heavily skewed target variable (price → log_price)

### 3. Feature Engineering

- Creating vehicle age (2024 - yearOfRegistration)

- Cleaning powerPS and kilometer

- Preparing the final numerical features

- Dropping non-informative/correlated columns

### 4. Advanced Categorical Encoding
| Feature Type         | Columns                                                   | Encoder         |
| -------------------- | --------------------------------------------------------- | --------------- |
| **High cardinality** | `model`, `brand`                                          | CatBoostEncoder |
| **Low cardinality**  | `vehicleType`, `gearbox`, `fuelType`, `notRepairedDamage` | OneHotEncoder   |
| **Numerical**        | `age`, `powerPS`, `kilometer`                             | passthrough     |


### 5. Model Training & Comparison  

- We train and evaluate:

  - Linear Regression

  - Random Forest Regressor

  - XGBoost Regressor (baseline and Hyperopt-tuned)

- Metrics used → Root Mean Squared Error (RMSE) on both log scale and original scale.

- **Model Performance Summary**

  | Model                        | RMSE (log) | RMSE (original) |
  | ---------------------------- | ---------- | --------------- |
  | Linear Regression            | ~0.55      | ~0.74           |
  | Random Forest                | ~0.50      | ~0.65           |
  | **XGBoost (baseline)**       | **~0.48**  | **~0.62**       |
  | **XGBoost (Hyperopt tuned)** | **~0.48**  | **~0.62**       |


### 6. Hyperparameter Tuning with Hyperopt

- Bayesian optimization (TPE) is used to tune XGBoost parameters.

### 7. Model Explainability

- Using SHAP values, the notebook produces:

  - SHAP summary plot

  - Feature importance breakdown

  - Residual analysis

### 8. Production-Ready Pipeline

- The final full preprocessing + XGBoost model is bundled using:
  ```python
  joblib.dump(pipeline, "vehicle.joblib")
  ```


- This saved model can be loaded in any Python environment for inference.


## Project Structure
```bash
vehicle-price-prediction/
│
├── data/
│   └── autos.csv / sampledautos.csv
│
├── notebooks/
│   └── vehicle.ipynb       # Final notebook
│
├── models/
│   └── vehicle.joblib           # Saved pipeline
│
├── README.md
└── requirements.txt
```


## Visualizations Included

* Histograms + KDE plots

* Log-scale distribution

* Scatter plots of predictions

* Residual distribution

* SHAP summary importance plot

##  Installation & Setup
* Clone this repository
  ```python
  git clone https://github.com/yourusername/vehicle-price-prediction.git
  cd vehicle-price-prediction
  ```

* Install dependencies
  ```python
  pip install -r requirements.txt
  ```

* Run the notebook
  ```python
    ## Open Jupyter or VS Code and explore:
    notebooks/vehicle_price_prediction.ipynb
  ```

##  Requirements

A full list is in requirements.txt, but key packages include:
* pandas

* numpy

* scikit-learn

* xgboost

* category_encoders

* hyperopt

* shap

* joblib

* seaborn

* matplotlib


## Acknowledgements

Dataset sourced from Kaggle’s Used Vehicles Dataset (German Autos).
Project built for machine learning practice and model pipeline development.
