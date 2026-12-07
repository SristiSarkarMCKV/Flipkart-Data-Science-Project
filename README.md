# Flipkart Customer Service Satisfaction (CSAT) Score Classification

This repository contains a Jupyter Notebook implementing an end-to-end machine learning pipeline for classifying **Flipkart Customer Service Satisfaction (CSAT) Scores** using customer support interaction data.

## 1. Data Loading & Initial Inspection
* **Data Source:** Pulls `Customer_support_data.csv` directly from a GitHub repository.
* **Dataset Dimensions:** 85,907 rows and 20 columns.
* **Features Included:**
  * **Identifiers & Metadata:** `Unique id`, `Order_id`, `Customer_City`
  * **Interaction Details:** `channel_name` (e.g., Inbound, Outcall), `category`, `Sub-category`, `Product_category`, `Item_price`, `Customer Remarks`
  * **Timestamps & Handling:** `order_date_time`, `Issue_reported at`, `issue_responded`, `Survey_response_Date`, `connected_handling_time`
  * **Agent Hierarchy & Shift:** `Agent_name`, `Supervisor`, `Manager`, `Tenure Bucket`, `Agent Shift`
  * **Target Variable:** `CSAT Score` (integer scale from 1 to 5)

## 2. Exploratory Data Analysis (EDA)
* **Severe Class Imbalance:** The target variable (`CSAT Score`) is heavily skewed toward positive ratings:
  * **Score 5:** 59,617 interactions (69.40%)
  * **Score 1:** 11,230 interactions (13.07%)
  * **Score 4:** 11,219 interactions (13.06%)
  * **Score 3:** 2,558 interactions (2.98%)
  * **Score 2:** 1,283 interactions (1.49%)
* **Missing Data Patterns:** Seven columns contain substantial missing values, largely due to interactions not tied to specific orders or missing telemetry:
  * `connected_handling_time`: 99.72% missing (85,665 rows)
  * `Customer_City`: 80.12% missing (68,828 rows)
  * `Product_category`: 79.98% missing (68,711 rows)
  * `Item_price`: 79.97% missing (68,701 rows)
  * `order_date_time`: 79.96% missing (68,693 rows)
  * `Customer Remarks`: 66.54% missing (57,165 rows)
  * `Order_id`: 21.22% missing (18,232 rows)
* **Channel Performance:** Visualizations compare overall CSAT counts alongside mean CSAT scores across support channels (`Outcall`, `Inbound`, and `Email`), showing that `Outcall` and `Inbound` achieve noticeably higher average satisfaction (~4.2–4.3) than `Email` (~3.9).
<img width="715" height="494" alt="image" src="https://github.com/user-attachments/assets/2938d4db-9569-4404-ad57-0c6f650e7056" />

## 3. Data Cleaning & Feature Engineering
To prevent target leakage and prepare raw fields for modeling, the `engineer_features` function applies the following transformations:
* **Duration & Lag Metrics:**
  * `response_time_mins`: Calculates the time elapsed between `Issue_reported at` and `issue_responded` in minutes (clipped at a minimum of `0`).
  * `order_to_issue_days`: Calculates the time elapsed between `order_date_time` and `Issue_reported at` in days (clipped at `0`).
* **Temporal Extraction:** Extracts `issue_hour`, `issue_dayofweek`, and a binary `is_weekend` flag from the issue report timestamp.
* **Text & Missingness Indicators:**
  * Creates binary flags (`has_remarks`, `has_order_id`, `has_product_category`) to capture whether optional/sparse data was provided.
  * Computes `remarks_char_len` to measure the length of customer feedback without using raw text directly.
* **Outlier Capping:** Coerces `Item_price` and `connected_handling_time` to numeric types and caps extreme values at the 99th percentile across `Item_price`, `connected_handling_time`, `response_time_mins`, and `order_to_issue_days`.
* **Dimensionality & PII Reduction:** Drops 11 high-cardinality IDs, raw timestamps, free-text fields, and personally identifiable/staff names (`Unique id`, `Customer Remarks`, `Order_id`, `Agent_name`, `Supervisor`, `Manager`, `Customer_City`, etc.).

## 4. Correlation Analysis
A Pearson correlation matrix evaluates linear relationships between the engineered numerical features and `CSAT Score`:
* **Strongest Negative Correlations (Associated with Lower CSAT):**
  * `remarks_char_len` (-0.1683): Customers who leave longer remarks tend to give lower satisfaction scores (dissatisfied customers write more detailed complaints).
  * `Item_price` (-0.1324): Higher-priced items correlate slightly with lower CSAT scores.
  * `response_time_mins` (-0.1137): Longer wait times for an initial response negatively impact satisfaction.
  * `has_product_category` (-0.0998) & `has_remarks` (-0.0869): Leaving a remark or having an associated product category slightly correlates with lower scores.
* **Strongest Positive Correlations (Associated with Higher CSAT):**
  * `connected_handling_time` (+0.1012): Longer active handling times show a slight positive correlation (though this column is 99.72% missing).
  * `order_to_issue_days` (+0.0705): Issues reported further out from the order date show a minor positive correlation.
* **Negligible Linear Impact:** Temporal features (`issue_hour`: 0.0212, `issue_dayofweek`: 0.0002, `is_weekend`: -0.0094) show virtually no linear correlation with CSAT on their own.
<img width="486" height="393" alt="image" src="https://github.com/user-attachments/assets/cd69792c-e7a4-4d05-9ed9-8dea4f7088b0" />
## 5. Train-Test Split & Preprocessing Pipeline

* **Target & Split:** Separates `CSAT Score` as `y` and performs an 80/20 stratified train-test split (`test_size=0.2`, `stratify=y`).

* **Categorical Handling:** Fills missing values in categorical columns with `"Missing"` and casts them to `str` prior to transformation.

* **ColumnTransformer Pipeline:**

  * **Numeric (`num`):** Median imputation (`SimpleImputer(strategy="median")`) followed by standardization (`StandardScaler()`).

  * **Categorical (`cat`):** Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`).

  * Drops any remaining unmapped columns (`remainder="drop"`).

## 6. Model Training, Hyperparameter Tuning & Evaluation

* **Baseline Models Evaluated:**

  * `LogisticRegression` (`max_iter=500`, `class_weight="balanced"`)

  * `RandomForest` (`n_estimators=120`, `max_depth=14`, `min_samples_leaf=10`, `class_weight="balanced_subsample"`)

  * `HistGradientBoosting` (`max_iter=150`, `learning_rate=0.08`, `max_depth=8`)

* **Hyperparameter Tuning (`RandomForest_Tuned`):**

  * Uses a stratified subset of up to 30,000 training rows (`X_tune`, `y_tune`) for faster search.

  * Runs `RandomizedSearchCV` (`n_iter=6`, `cv=3`, optimizing `scoring="f1_macro"`) over `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf` on a `balanced_subsample` `RandomForestClassifier`, then refits the best estimator on the full `X_train`.

  * **Best Tuned Hyperparameters:** `{'clf__n_estimators': 100, 'clf__min_samples_split': 2, 'clf__min_samples_leaf': 5, 'clf__max_depth': None}`.

* **Model Comparison Summary (Test Set, 17,182 rows):**

  | Model | Accuracy | Macro F1 | Weighted F1 | Weighted Precision | Weighted Recall |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | `LogisticRegression` | 0.3071 | 0.2138 | 0.3668 | 0.6100 | 0.3071 |
  | `RandomForest` | 0.3454 | 0.2314 | 0.3962 | 0.6225 | 0.3454 |
  | `HistGradientBoosting` | 0.7020 | 0.2105 | 0.6014 | 0.5623 | 0.7020 |
  | `RandomForest_Tuned` | 0.4118 | 0.2464 | 0.4677 | 0.6043 | 0.4118 |
<img width="428" height="120" alt="image" src="https://github.com/user-attachments/assets/a6c31e3b-4149-4153-b8f2-5a470f60c9b7" />

* **Classification Report & Confusion Matrix (`RandomForest_Tuned`):**

  * Achieves the highest **Macro F1 (0.2464)** among the compared models, improving recall on minority/lower CSAT classes compared to `HistGradientBoosting` (which reaches 0.7020 accuracy largely by favoring the dominant class 5).

  * Per-class F1 scores on `RandomForest_Tuned`: Class 1 (0.36), Class 2 (0.03), Class 3 (0.07), Class 4 (0.20), and Class 5 (0.56).

  * A seaborn heatmap plots the confusion matrix across actual vs. predicted CSAT scores (1–5).
<img width="369" height="407" alt="image" src="https://github.com/user-attachments/assets/5d98931b-7d84-41b1-941f-4d8a112ae2cc" />

## 7. Feature Importance

* Extracts `feature_importances_` from the tuned Random Forest classifier (`clf_best`) mapped to the preprocessed feature names (`prep_best.get_feature_names_out()`), displaying the **Top 15** features in a horizontal bar chart.

* **Top Drivers:** `num__remarks_char_len` (~0.11) leads, followed by `num__response_time_mins` (~0.10), `num__issue_hour` (~0.08), `num__issue_dayofweek` (~0.055), and `num__Item_price` (~0.05), alongside order/channel/shift/tenure features such as `num__has_order_id`, `cat__Agent Shift_Morning`, and `cat__Tenure Bucket_>90`.
* <img width="507" height="291" alt="image" src="https://github.com/user-attachments/assets/0c49f57d-b40f-4e98-a33d-5ad84f35d027" />
