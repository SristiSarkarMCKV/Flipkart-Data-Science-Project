# Flipkart Customer Service Satisfaction (CSAT) Prediction

An end-to-end machine learning classification pipeline built to predict **Customer Satisfaction (`CSAT Score` on a 1–5 scale)** across **85,907** Flipkart customer support interactions. The project identifies operational bottlenecks across support channels, agent tenure brackets, response turnaround times and free-text customer remarks to guide customer experience improvements.

---

## 1\. Business Context & Problem Statement

In competitive e-commerce ecosystems, responsive and effective customer support directly drives brand loyalty and customer retention. By analyzing historical support tickets, interaction channels, agent hierarchy metadata and customer feedback, this project addresses three core objectives:

1. **Multi-Class CSAT Prediction:** Classify support interactions into `CSAT Score` tiers (`1` through `5`) using structured operational metadata alongside unstructured `Customer Remarks`.  
2. **Driver Identification:** Quantify how response delays, support channels (`Inbound`, `Outcall` and `Email`), issue categories and agent experience levels impact satisfaction scores.  
3. **Actionable CX Recommendations:** Translate model coefficients and exploratory findings into concrete queue prioritization, SLA alerting and agent coaching interventions.

---

## 2\. End-to-End System & ML Pipeline Architecture

```mermaid
flowchart LR
    A[Raw Dataset<br/>85,907 rows x 20 cols] --> B[Data Audit & Cleaning<br/>Timestamp Parsing &<br/>3,128 Anomaly Flags]
    B --> C[Outlier Winsorization<br/>99th Percentile Caps on<br/>Response Time & Item Price]
    C --> D[Feature Engineering<br/>Response Delay, Order Lag,<br/>Temporal & Text Stats]
    D --> E[Stratified 80/20 Split<br/>Leakage-Safe ColumnTransformer]
    E --> F1[Numeric Pipeline<br/>Median Imputer + StandardScaler]
    E --> F2[Categorical Pipeline<br/>OneHotEncoder min_freq=15]
    E --> F3[Text Pipeline<br/>TF-IDF 1-2 N-Grams max=500]
    F1 & F2 & F3 --> G[Model Training & Tuning<br/>Logistic Regression, Random Forest,<br/>Extra Trees + RandomizedSearchCV]
    G --> H[Evaluation & Explainability<br/>Weighted/Macro F1, Confusion Matrix<br/>& Feature Coefficients]
```

&nbsp;

### Data & Feature Transformation Flow

```mermaid
graph TD
    subgraph Raw_Inputs [Raw Input Schema]
        R1[Timestamps:<br/>Issue_reported at, issue_responded, order_date_time]
        R2[Categoricals:<br/>channel_name, category, Sub-category,<br/>Product_category, Tenure Bucket, Agent Shift, Manager]
        R3[Numerics:<br/>Item_price, connected_handling_time]
        R4[Free Text:<br/>Customer Remarks]
    end

    subgraph Engineered_Features [Model-Ready Feature Space]
        E1[response_time_mins_capped<br/>is_negative_resp_time<br/>order_to_issue_hours<br/>reported_hour, reported_dayofweek, is_weekend]
        E2[Frequency-Filtered One-Hot Matrix<br/>Explicit 'Missing' Product_category]
        E3[Item_price_capped<br/>connected_handling_time dropped 99.7% null]
        E4[has_remarks, remarks_length, remarks_word_count<br/>500 TF-IDF Unigram & Bigram Features]
    end

    R1 --> E1
    R2 --> E2
    R3 --> E3
    R4 --> E4
```

&nbsp;

---

## 3\. Dataset Overview & Hygiene Audit

The raw dataset (`Customer_support_data.csv`) contains **85,907 records** and **20 features** with zero duplicate rows.

| Feature Group | Columns | Missingness & Handling Strategy |
| :---- | :---- | :---- |
| **Target Variable** | `CSAT Score` (`1` to `5`) | `0%` missing; heavily skewed toward score `5` (`69.40%`) and score `1` (`13.07%`) |
| **Timestamps** | `Issue_reported at`, `issue_responded`, `order_date_time`, `Survey_response_Date` | Parsed into `response_time_mins` and `order_to_issue_hours`; `3,128` negative intervals flagged via `is_negative_resp_time` and imputed |
| **Support & Routing** | `channel_name`, `category`, `Sub-category` | `0%` missing; encoded via `OneHotEncoder(min_frequency=15)` |
| **Agent Metadata** | `Agent_name`, `Supervisor`, `Manager`, `Tenure Bucket`, `Agent Shift` | `0%` missing; `Tenure Bucket`, `Agent Shift` and `Manager` retained while high-cardinality raw agent IDs are excluded |
| **Order & Product** | `Order_id`, `Product_category`, `Item_price`, `Customer_City` | `79.9%–80.1%` missing; `Product_category` imputed as `'Missing'`, `Order_id` converted to `has_order_details` and `Item_price` capped at the 99th percentile |
| **Unstructured Text** | `Customer Remarks` | `66.54%` missing; converted into length and presence indicators plus a 500-feature TF-IDF matrix |
| **Dropped Sparse Field** | `connected_handling_time` | `99.72%` missing (`85,665` nulls); excluded from modeling |

---

## 4\. Exploratory Data Analysis & Key Insights

### 4.1 CSAT Polarization & Support Channel Effectiveness

![CSAT Score Distribution and Support Channel Performance](csat_distribution_and_channels.png)

* **Polarized Ratings:** Nearly seven in ten interactions (`69.40%` or `59,617` tickets) receive the maximum rating of `5` while `13.07%` (`11,230` tickets) receive the minimum rating of `1`. Mid-tier ratings (`2` and `3`) account for less than `4.5%` combined.  
* **Channel Gap:** Voice channels perform consistently well (`Outcall` averages `4.27` CSAT across `14,742` tickets and `Inbound` averages `4.25` across `68,142` tickets) whereas `Email` lags behind at `3.90` mean CSAT across `3,023` tickets.

### 4.2 Agent Tenure, Issue Categories & Response Delay Impact

![Operational Drivers of CSAT](eda_operational_drivers.png)

* **Agent Learning Curve:** Agents in `On Job Training` record the lowest average satisfaction (`4.15` CSAT across `25,523` tickets) and steadily improve through `0–30` days (`4.26`), `31–60` days (`4.30`) and peak at `61–90` days (`4.35`).  
* **Category Friction:** High-volume transactional categories like `Returns` (`4.35`) and `Payments related` (`4.35`) score strongly while `Product Queries` (`4.04`) and `Order Related` (`4.10`) show lower satisfaction.  
* **Response Time Sensitivity:** Valid interactions have a median initial response time of **6.0 minutes** yet tickets rated `1` experience an average capped response delay of **350.4 minutes** compared to **127.3 minutes** for tickets rated `5`.  
* **Remarks Signal:** Tickets where customers leave written `Customer Remarks` average `4.07` CSAT compared to `4.33` when no remarks are left because dissatisfied customers frequently write feedback explaining unresolved issues.

---

## 5\. Model Experimentation & Evaluation Results

All preprocessing transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder` and `TfidfVectorizer`) are wrapped inside a `scikit-learn` `Pipeline` fitted strictly on the **80% stratified training set** (`68,725` rows) and evaluated on the **20% holdout test set** (`17,182` rows).

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :---- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Base)** | **0.7231** | **0.6213** | **0.7231** | **0.6363** | **0.2542** |
| **Logistic Regression (Tuned C=0.5)** | 0.7230 | 0.5917 | 0.7230 | 0.6358 | 0.2528 |
| **Random Forest (Base)** | 0.7131 | 0.5929 | 0.7131 | 0.6132 | 0.2232 |
| **Extra Trees (Base)** | 0.7035 | 0.5997 | 0.7035 | 0.5909 | 0.1937 |

### Model Explainability & Error Diagnostics

![Confusion Matrix and Top Predictive Features](model_explainability_and_cm.png)

* **Linear Model Advantage on High-Dimensional Sparse Features:** Multinomial Logistic Regression outperforms tree ensembles (`72.31%` accuracy and `0.6363` weighted F1) because combining 500 TF-IDF n-grams with one-hot encoded categorical variables creates a sparse feature space where linear decision boundaries generalize cleanly.  
* **Dominant Text Sentiment Drivers:** Top model coefficients are led by explicit sentiment tokens in `Customer Remarks` including negative terms (`worst`, `poor`, `bad`, `disconnected` and `pathetic`) and positive terms (`thank`, `thanks`, `good`, `nice`, `excellent` and `best`).  
* **Minority Class Behavior:** As shown in the confusion matrix, the classifier separates extreme `5`\-star and `1`\-star interactions effectively while mid-scale scores (`2`, `3` and `4`) are rarely predicted due to severe class sparsity and overlapping feature distributions.

---

## 6\. Business Recommendations

1. **Automated SLA Escalation for Email & Delayed Queues:** Introduce a 15-minute response SLA alert for incoming tickets and prioritize `Email` queues (`3.90` mean CSAT) to prevent prolonged response delays from driving `1`\-star ratings.  
2. **Structured Mentorship for `On Job Training` Agents:** Pair new agents (`4.15` mean CSAT) with experienced `61–90` day peers (`4.35` mean CSAT) and provide guided resolution playbooks for `Product Queries` and `Order Related` tickets.  
3. **Real-Time Sentiment Triage on Customer Remarks:** Deploy automated keyword alerts on incoming remarks containing high-risk terms (`worst`, `poor`, `disconnected` and `pathetic`) so supervisors can trigger proactive recovery callbacks.

---

## 7\. Repository Structure & Execution Guide

```
├── Customer_support_data.csv                     # Raw Flipkart customer support dataset (85,907 rows)
├── Flipkart_CSAT_Classification_End_to_End.ipynb # Complete modular Jupyter and Google Colab notebook
├── csat_distribution_and_channels.png            # Target distribution & channel performance chart
├── eda_operational_drivers.png                   # Tenure, category & response delay visual analysis
├── model_explainability_and_cm.png               # Confusion matrix & top feature importance chart
└── README.md                                     # Project documentation & analytical summary
```

### Quickstart

```sh
# 1. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn

# 2. Launch Jupyter Notebook or Google Colab
jupyter notebook Flipkart_CSAT_Classification_End_to_End.ipynb
```

&nbsp;