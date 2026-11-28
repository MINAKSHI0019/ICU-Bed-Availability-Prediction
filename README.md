# ICU Bed Availability Prediction — Research Prototype
## Live Application

[![Launch App](https://img.shields.io/badge/Streamlit-Launch_App-FF4B4B?logo=streamlit&logoColor=white)](https://icu-bed-availability-prediction.streamlit.app/)

Explore the interactive healthcare analytics dashboard, admission-level predictions, probability distributions and machine learning model evaluation.


An educational machine learning project using emergency patient encounter data to estimate whether an encounter ends within 24 hours of arrival. This is a proxy for short stays, not actual ICU bed availability. The dataset has no ICU admission, current occupancy, or forecast snapshot. Encounter endings may include transfers or deaths. Do not use for clinical decisions.

## Run locally
```bash
pip install -r requirements.txt
python train.py /path/to/train.csv
streamlit run app.py
```
The trained model is included; the dashboard can run without the original dataset using fictional demo admissions. Only load trusted model files. For Colab, open analysis.ipynb and upload the requested files.

## Methodology
- Remove 80 exact duplicates and 80 remaining rows with conflicting patient IDs (40 IDs).
- Parse mixed dates, standardize age and categories, convert apparent Fahrenheit temperatures to Celsius, and replace out-of-range values with missing values. Range checks are heuristic, not clinical validation.
- Impute missing numerical values with training medians and categories with training modes; scale and one-hot encode.
- Exclude patient IDs, length of stay, deterioration, ventilator use and discharge disposition from features to reduce leakage. Assumes remaining measurements are available at arrival; this is not verified.
- Define positive outcome as length of stay <= 1 day. Split chronologically 60/20/20; select model by validation average precision, evaluate on held-out test.

## Results
3,960 usable rows; 182 positive outcomes. Logistic regression selected over random forest. Test ROC-AUC 0.838; average precision 0.293 (test prevalence 0.051); Brier score 0.043. At threshold 0.5, only 1 of 40 positive test cases is detected (recall 2.5%). This is a major limitation; threshold tuning and external validation are needed. See metrics.json for full results. Probabilities are not externally calibrated and the dashboard sum is an illustrative expected short-encounter count, not a forecast of actual beds.

![Outcome distribution](length_of_stay.png)
![Confusion matrix](confusion_matrix.png)

## Data and privacy
Original hackathon CSV is intentionally excluded. Do not publish patient-level data or trained artifacts unless the dataset terms and privacy permissions allow it. The included model is for local educational use; remove it from public uploads if permission is unclear. Demo rows are fictional. No external clinical validation has been performed.
## Dashboard Preview

### 1. Prediction Dashboard
![Dashboard](screenshots/dashboard.png)

### 2. Probability Distribution and Prediction Categories
![Predictions](screenshots/predictions.png)

### 3. Individual Admission Form
![Patient Input](screenshots/patient_input.png)

### 4. Model Evaluation
![Model Evaluation 1](screenshots/model_evaluation1.png)

![Model Evaluation 2](screenshots/model_evaluation2.png)
