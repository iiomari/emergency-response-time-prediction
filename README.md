# Predicting Emergency Response Time for Traffic Accidents

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iiomari/emergency-response-time-prediction/blob/main/notebooks/Emergency_Response_Time_Prediction.ipynb)

**If an accident occurs, how long will the emergency response take?**

This project predicts emergency response time (in minutes) for traffic accidents at the moment of dispatch,
using only information available at that time: hour, area type, road type, weather, visibility,
congestion and dispatch priority.

Course project for **Big Data Analytics (ISY 356)**, King Saud University. Instructor: Dr. Meraj.
Team repository: [moath-04/Big-Data-Project](https://github.com/moath-04/Big-Data-Project).

**Live demo:** [demo.omar0.sa](https://demo.omar0.sa) — a pixel city where you set the hour, weather, traffic, road and area, and the model estimates the response time live in the browser (same Linear Regression, verified against Python on the test set).

## Results

| Method | Validation MAE (min) | Test MAE (min) |
|---|---|---|
| Baseline (training median) | 6.18 | 6.21 |
| **Linear Regression (selected)** | **3.09** | **3.00** |
| Random Forest | 3.08 | – |
| Decision Tree (max_depth=8) | 3.14 | – |
| Decision Tree (default) | 4.00 | – |

Linear Regression reduced the test MAE by **3.21 minutes (about 52%)** compared with the median baseline.
It was selected over Random Forest because their validation MAE was practically the same (0.01 min apart),
while Linear Regression is simpler and showed no overfitting (train 3.02 vs. validation 3.09).

![Model comparison](figures/model_comparison.png)

### Key findings (training set)

- **Area type** had the strongest association with response time: rural median 34.8 min, suburban 20.6, urban 17.6.
- **Fog** (25.2 min) and **snow** (22.8 min) were associated with longer responses than clear weather (19.1 min).
- **Standard** dispatch priority had longer responses (22.3 min) than High (18.8) and Medium (18.0).
- Congestion and hour showed almost no linear association with response time.
- Errors were higher for long responses above 40 minutes (MAE 4.47 min) and in snow (3.71 min).

![Response time by area type](figures/response_time_by_area.png)

## Dataset

- **Source:** [Emergency Dispatch and Traffic Physics Dataset](https://www.kaggle.com/datasets/razanihababdellatif/emergency-dispatch-and-traffic-physics-dataset) (Kaggle)
- **Size:** 200,000 records, 29 attributes (synthetic, about 38 MB)
- **Target:** `Actual_Response_Time_min`
- **Used for modeling:** 8,213 accident records (`Accident_Occurred = 1`). Non-accident records have a response time of zero.

The raw file is not stored in this repository. The cleaned accident data is in
[`data/processed/accidents_clean.csv`](data/processed/accidents_clean.csv).

## Method

1. **Cleaning:** removed 597 duplicate rows, standardized weather labels (`"Rain"`, `"rain"`, `" RAIN"` → `rain`),
   replaced 104 unrealistic speeds (999 km/h), kept `"None"` in `Intersection_Type` as a category.
   Details: [`reports/DATA_CLEANING.md`](reports/DATA_CLEANING.md).
2. **Chronological split:** accidents sorted by time; earliest 80% for training (6,570), latest 20% for testing (1,643).
   The training set was split again in time order into training (5,256) and validation (1,314).
3. **Preprocessing (scikit-learn Pipeline, fitted on training data only):** median imputation for missing visibility,
   one-hot encoding for categorical features.
4. **Modeling:** Linear Regression, Decision Tree and Random Forest compared on the validation set using MAE.
5. **Evaluation:** the selected model was retrained on the full training set and evaluated once on the test set.

`Baseline_Expected_Response_Time_min` (correlation 0.80 with the target) was **not** used, because its
availability at dispatch time could not be confirmed. Using it could leak information about the target.

## Repository structure

```
├── notebooks/
│   └── Emergency_Response_Time_Prediction.ipynb   # full analysis and modeling
├── data/
│   ├── raw/                     # place the Kaggle CSV here (not included)
│   └── processed/
│       └── accidents_clean.csv  # 8,213 cleaned accident records
├── figures/                     # charts used in this README
├── reports/
│   └── DATA_CLEANING.md
├── docs/                        # live pixel-city demo (GitHub Pages)
├── app/                         # Streamlit demo
│   ├── app.py
│   └── export_model.py
└── requirements.txt
```

## How to run

**Notebook:** click the *Open in Colab* badge above. The notebook clones this repository automatically.
To rerun the cleaning steps, download the raw CSV from Kaggle into `data/raw/`; otherwise start from Section 4.

**Interactive demo (Streamlit):**

```bash
pip install -r requirements.txt
python app/export_model.py      # rebuilds the final model; prints Test MAE 3.0
streamlit run app/app.py
```

## Team

| Member | Responsibility |
|---|---|
| Moath Alshayiqi | Data inspection and cleaning |
| Meshari Alqahtani | Exploratory data analysis and visualization |
| Omar Alharbi | Data splitting, preprocessing, modeling and evaluation |

## Limitations

- The dataset is synthetic, so the results describe simulated patterns and do not establish real-world performance.
- Evaluation uses a single chronological holdout period.
- Only seven features were used; missing visibility was imputed with the overall training median.
- Results do not establish readiness for real-world emergency dispatch.

## Tools

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Streamlit · Google Colab
