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
