# Lab 12 – Open-Ended Lab: Delivery Time Estimator & 45-Minute Delay Alert System

**Course:** CS-402L: Data Science Lab (Semester CS-VII)  
**Institution:** Air University Islamabad – Kamra Campus  
**Lab Instructor:** Mustajab Hussain  

---

## 1. Problem Definition & User Need

- **Target User:** Delivery dispatch coordinator / restaurant operations manager.
- **Decision to Make:** Before an order leaves the kitchen, estimate how long delivery will take (in **minutes**) and decide whether to trigger a **Delay Alert** so staff can assign a priority courier, adjust routing, or proactively notify the customer.
- **Fixed Cutoff (Threshold):** **45 minutes**
  - **Positive Class (`1` – Delay Alert):** `Delivery_Time_min >= 45`
  - **Negative Class (`0` – On-Time):** `Delivery_Time_min < 45`
  - **Justification:** Standard food-delivery Service Level Agreements (SLAs) promise delivery within 45 minutes. Crossing this boundary causes cold food, dissatisfied customers, and voucher/refund costs.
- **Primary Classification Metric (Chosen Before Modeling):** **Recall**
  - **Cost of Errors:** A **missed delay (False Negative)** leaves an order unflagged until it breaches the 45-minute SLA, resulting in customer complaints and refunds. A **false alarm (False Positive)** only prompts a low-cost dispatch check or early customer heads-up. Because missed delays cost substantially more than false alarms, **Recall** is the primary classification metric (while monitoring Precision and F1 to avoid excessive false alarms).

---

## 2. Dataset Source, Units & Features

- **Dataset:** `Food_Delivery_Times.csv` (*Food Delivery Time Prediction*, public non-sensitive dataset originally published on [Kaggle](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) and mirrored on public GitHub: `https://raw.githubusercontent.com/debaratibose/Delivery-Time-Prediction/main/Food_Delivery_Times.csv`).
- **CSV Location:** Place the CSV at `data/Food_Delivery_Times.csv` (included in this repository as public, non-sensitive data).

| Column | Role | Type | Unit / Allowed Values |
| :--- | :--- | :--- | :--- |
| `Distance_km` | Input feature | Numerical | Kilometers (`0.5` – `20.0 km`) |
| `Preparation_Time_min` | Input feature | Numerical | Minutes (`5` – `30 minutes`) |
| `Courier_Experience_yrs` | Input feature | Numerical | Years (`0.0` – `10.0 years`) |
| `Weather` | Input feature | Categorical | `Clear`, `Rainy`, `Foggy`, `Snowy`, `Windy` |
| `Traffic_Level` | Input feature | Categorical | `Low`, `Medium`, `High` |
| `Time_of_Day` | Input feature | Categorical | `Morning`, `Afternoon`, `Evening`, `Night` |
| `Vehicle_Type` | Input feature | Categorical | `Bike`, `Scooter`, `Car` |
| `Order_ID` | **Excluded** | Identifier | Unique order ID (`1` – `1000`), dropped to prevent memorization |
| `Delivery_Time_min` | **Regression target** | Numerical | **Minutes** (observed range: `8` – `153 minutes`) |
| `Delay_Alert` | **Classification target** | Binary (`0`/`1`) | Derived as `1` if `Delivery_Time_min >= 45` else `0` |

All 7 input features are known before dispatch; neither target nor any post-outcome leakage fields are included in `X`.

---

## 3. Pandas Data Investigation & Cleaning Decision

Running `train_model.py` inspects the dataset with `df.info()`, `df.isna().sum()`, and `df.duplicated().sum()`:

- **Shape & Types (`df.info()`):** `1,000` rows × `9` columns (`int64`: `Order_ID`, `Preparation_Time_min`, `Delivery_Time_min`; `float64`: `Distance_km`, `Courier_Experience_yrs`; `str`: `Weather`, `Traffic_Level`, `Time_of_Day`, `Vehicle_Type`).
- **Missing Values (`df.isna().sum()`):**
  - `Weather`: **30** missing
  - `Traffic_Level`: **30** missing
  - `Time_of_Day`: **30** missing
  - `Courier_Experience_yrs`: **30** missing
  - `Order_ID`, `Distance_km`, `Vehicle_Type`, `Preparation_Time_min`, `Delivery_Time_min`: **0** missing
  - Total rows with at least one missing value: **117 rows (11.7%)**.
- **Duplicate Rows (`df.duplicated().sum()`):** **0** exact duplicates (and **0** duplicates even after ignoring `Order_ID`).
- **Row Count Before vs. After Cleaning:**
  - **Before cleaning:** `1,000` rows
  - **After cleaning:** `1,000` rows
- **Justified Cleaning Decision (Retain & Impute Inside Pipelines):**
  - All 1,000 records have valid, positive targets (`Delivery_Time_min` between `8` and `153` minutes) and valid core predictors (`Distance_km`, `Preparation_Time_min`, `Vehicle_Type`). Dropping the 117 rows with a missing feature would discard 11.7% of genuine delivery orders and shrink training data unnecessarily.
  - Instead, we **retain all 1,000 rows** and handle missing values inside each scikit-learn `Pipeline` (`SimpleImputer(strategy="median")` for numerical columns, `SimpleImputer(strategy="most_frequent")` for categorical columns), fitted **strictly on training rows only** to prevent data leakage. High delivery times (e.g., 123–153 min) occur on long routes (15–19 km) and are retained as authentic severe-delay cases.

---

## 4. Data Split & Training-Set Exploration

Because each row is an independent order with no timestamp column, we reserve the **20% test set first** and split the remaining 80% into **60% training** and **20% validation**, stratified by the binary target with `random_state = 42`. The exact same partitions are used for every model, and both classes appear in every partition:

| Partition | Rows | Class 0 (On-Time `< 45m`) | Class 1 (Delay `>= 45m`) | Positive Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Training (60%)** | 600 | 195 | 405 | 67.5% |
| **Validation (20%)** | 200 | 65 | 135 | 67.5% |
| **Test (20%, held out)** | 200 | 65 | 135 | 67.5% |

### Training-Set Grouped Summaries & Patterns

**By `Traffic_Level` (training rows only, `n = 600`):**

| Traffic_Level | Orders | Mean Delivery (min) | Median Delivery (min) | Delay Rate (`>= 45m`) |
| :--- | :---: | :---: | :---: | :---: |
| Low | 230 | 53.57 | 53.0 | 62.17% |
| Medium | 238 | 56.13 | 54.0 | 67.23% |
| High | 115 | 64.66 | 65.0 | 79.13% |
| Missing (`NaN`) | 17 | 60.71 | 54.0 | 64.71% |

**By `Weather` (training rows only, `n = 600`):**

| Weather | Orders | Mean Delivery (min) | Delay Rate (`>= 45m`) |
| :--- | :---: | :---: | :---: |
| Clear | 274 | 52.19 | 60.58% |
| Windy | 61 | 56.69 | 63.93% |
| Rainy | 132 | 59.13 | 71.97% |
| Foggy | 67 | 60.34 | 76.12% |
| Snowy | 53 | 69.79 | 83.02% |
| Missing (`NaN`) | 13 | 64.92 | 76.92% |

**Numerical Correlations with `Delivery_Time_min` (training rows):** `Distance_km` = **+0.764**, `Preparation_Time_min` = **+0.291**, `Courier_Experience_yrs` = **-0.092**.

**Pattern Informing Feature Choices:** Delivery duration increases sharply with distance (`r = +0.764`), heavy traffic (+11.1 minutes average over Low traffic, raising delay risk from 62.2% to 79.1%), and adverse weather (+17.6 minutes in Snowy vs. Clear weather, raising delay risk from 60.6% to 83.0%). Including both numerical predictors (`Distance_km`, `Preparation_Time_min`, `Courier_Experience_yrs`) and operational context (`Weather`, `Traffic_Level`, `Time_of_Day`, `Vehicle_Type`) directly captures these effects.

---

## 5. Model Comparison & Selection (Validation Set)

All preprocessing (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, and `StandardScaler` for Linear Regression, Logistic Regression, and SVM) is encapsulated inside each scikit-learn `Pipeline` and fitted strictly on training rows.

### Regression: Linear Regression vs. Median Baseline

| Model | Validation MAE (minutes) | Notes |
| :--- | :---: | :--- |
| **Median Baseline** (always predicts training median `56.00 min`) | **17.59 minutes** | Naive constant benchmark |
| **Linear Regression Pipeline** | **6.05 minutes** | **11.55 min lower MAE (65.6% error reduction)** |

### Four-Classifier Comparison (Primary Metric: Validation Recall)

| Classifier | Key settings | Validation score | Trade-off |
| :--- | :--- | :---: | :--- |
| **Logistic Regression** | `max_iter=1000`, default regularization, scaled numericals | **Recall: 0.9407** | Highest Precision (`0.9695`, 4 FP) and F1 (`0.9549`), but missed 8 delays (`FN = 8`) vs. Random Forest's 7. |
| **Decision Tree** | `max_depth=5`, `min_samples_leaf=5` | **Recall: 0.8667** | Simple, interpretable rules, but missed 18 real delays (`FN = 18`, Precision `0.9435`, F1 `0.9035`). |
| **Random Forest** | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=3` | **Recall: 0.9481** | **Highest Recall** (caught 128/135 delays; only `FN = 7`) while keeping strong Precision (`0.9343`, 9 FP) and F1 (`0.9412`). |
| **Support Vector Machine (SVM)** | `kernel='rbf'`, `C=1.0`, scaled numericals | **Recall: 0.9037** | High Precision (`0.9606`, 5 FP), but missed 13 real delays (`FN = 13`, F1 `0.9313`). |

### Final Classifier Choice

We select **Random Forest** because it achieved the **highest validation Recall (`0.9481`, fewest missed delays: `FN = 7`)**, outperforming Logistic Regression (`0.9407`, `FN = 8`), SVM (`0.9037`, `FN = 13`), and Decision Tree (`0.8667`, `FN = 18`). Although Logistic Regression had slightly higher Precision (`0.9695` vs. `0.9343`, 5 fewer false alarms), missing an SLA breach costs a dispatcher significantly more than checking a few extra flagged orders. Random Forest also captures nonlinear interactions (such as long distances combined with Snowy weather or High traffic).

---

## 6. Independent Test Set Results (Evaluated Once, `n = 200`)

### Regression Test Performance
- **Median Baseline Test MAE:** `18.38 minutes`
- **Linear Regression Test MAE:** **`6.74 minutes`**

### Selected Classifier Test Performance (`Random Forest`)
- **Recall (Primary Metric):** **`0.9333`** (126 of 135 delays caught)
- **Precision:** `0.9197`
- **F1-Score:** `0.9265`
- **Accuracy:** `0.9000`

### Test Confusion Matrix

| | Predicted 0 (On-Time `< 45m`) | Predicted 1 (Delay Alert `>= 45m`) |
| :--- | :---: | :---: |
| **Actual 0 (On-Time `< 45m`)** | **54** (TN) | **11** (FP) |
| **Actual 1 (Delay `>= 45m`)** | **9** (FN) | **126** (TP) |

---

## 7. Project Structure & How to Run

```text
Lab_12/
├── train_model.py          # EDA, 60/20/20 split, model comparison, test eval, saves model/models.joblib
├── app.py                  # Streamlit prediction website with input validation & cached pipelines
├── requirements.txt        # pandas, scikit-learn, streamlit, joblib
├── README.md               # Investigation, results, test verification & screenshots
├── .gitignore              # Excludes .venv/, __pycache__/, and generated model/ files
├── data/
│   └── Food_Delivery_Times.csv
└── screenshots/
    ├── case1_below_cutoff.png
    ├── case2_above_cutoff.png
    └── case3_invalid_input.png
```

From the `Lab_12/` project root, run:

```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). Stop the server with `Ctrl+C`.

---

## 8. Live Verification Checks, Python Agreement & Practical Limitation

### Three Documented Browser Checks

| Test Case | Inputs Entered | Expected Behaviour | Actual Streamlit Output | Direct Python Check (Unrounded) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Below Cutoff (`< 45 min`)** | Distance: `3.5 km`, Prep: `10 min`, Experience: `6.0 yrs`, Weather: `Clear`, Traffic: `Low`, Time: `Afternoon`, Vehicle: `Bike` | Estimate well below 45 min; classifier returns **On-Time (`< 45 min`)** | **`21.68 minutes`** (`Unrounded: 21.675431 minutes`); **`On-Time (< 45 min)`** (Delay prob: `9.9%`) | `21.675431 minutes`, class `0` (`On-Time (< 45 min)`), prob `0.099188` — **Exact match** |
| **2. At / Above Cutoff (`>= 45 min`)** | Distance: `15.0 km`, Prep: `24 min`, Experience: `2.0 yrs`, Weather: `Rainy`, Traffic: `High`, Time: `Evening`, Vehicle: `Car` | Estimate above 45 min; classifier raises **Delay Alert (`>= 45 min`)** | **`89.72 minutes`** (`Unrounded: 89.720498 minutes`); **`Delay Alert (>= 45 min)`** (Delay prob: `95.0%`) | `89.720498 minutes`, class `1` (`Delay Alert (>= 45 min)`), prob `0.949504` — **Exact match** |
| **3. Invalid Entry (after Case 2)** | Distance: `25.5` (out of range `> 20`), Prep: `abc` (non-numeric), Experience: `2.0` | Reject submission, identify both invalid fields, and **hide Case 2's previous prediction** | Previous prediction cleared (`0` metrics shown); red error box flagged both **Distance** (`25.5 km`, allowed `0.5 to 20 km`) and **Preparation Time** (`abc`, non-numeric) | N/A (blocked cleanly by form validation before model inference) |

### Practical Limitation & Case Requiring Manual Verification

- **Limitation:** Both models were trained on 1,000 historical orders (`0.5–20 km`, `5–30 min` prep) and cannot observe sudden road closures, live restaurant bottlenecks, or batched multi-order trips. With a test MAE of **6.74 minutes**, orders predicted near the 45-minute boundary carry elevated uncertainty.
- **Concrete Error / Disagreement Case:** On Order `#329` (`Distance = 8.68 km`, `Preparation = 8 min`, `Weather = Rainy`, `Traffic = Medium`), **Linear Regression** estimated **`46.54 minutes`** (`>= 45`), whereas **Random Forest** predicted **`On-Time (0)`** — and the actual delivery took **`52 minutes`**. Because the two models optimize different objectives (minimizing average absolute minutes error vs. binary threshold classification), the website explicitly keeps **both outputs visible**, shows a disagreement warning whenever they cross the 45-minute cutoff in opposite directions, and advises the dispatcher to verify live rain/traffic and kitchen backlog before acting.

---

## 9. Browser Demonstration Screenshots

### Case 1 – Below Cutoff (`On-Time`)
![Case 1 - Below Cutoff](screenshots/case1_below_cutoff.png)

### Case 2 – At / Above Cutoff (`Delay Alert`)
![Case 2 - Above Cutoff](screenshots/case2_above_cutoff.png)

### Case 3 – Invalid Entry (Field-Specific Error & Previous Prediction Cleared)
![Case 3 - Invalid Input](screenshots/case3_invalid_input.png)
