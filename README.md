# Diabetes Risk Explorer

An interactive app and a small Python package to explore a public diabetes dataset, train a classifier and explain its scores with SHAP, including a check of how much the model adds to a rule with two thresholds.

![App page that scores a profile and shows the contribution of each variable](assets/app_predict.png)

*The app scores a profile, says whether the laboratory values already decide the answer, and shows what moves the score.*

> This is a demonstration on a public dataset. It is not a medical device and must not be used for diagnosis or for decisions about health.

## Overview

The dataset has 100,000 records with age, BMI, hypertension, heart disease, HbA1c, blood glucose, gender, smoking history and a diabetes label. Two things make it harder to judge a model than it seems:

- **The classes are imbalanced.** Only 8.5% of the records are positive, so a model that always answers "no" is right 91.5% of the time.
- **Two variables nearly define the label.** HbA1c and glucose are used to diagnose diabetes. A classifier that receives them can score well without learning anything about risk.

Built in a team of two.

## Approach

```mermaid
flowchart LR
    A[CSV] --> B[Cleaning] --> C[Stratified split]
    C -->|train 80%| D[Cross-validation<br>5 models, with and without SMOTE]
    D --> E[LightGBM]
    C -->|test 20%| F[Evaluation]
    E --> F
    E --> G[SHAP]
    F --> H[Streamlit app]
    G --> H
```

- **Cleaning.** Records without smoking history, 18 records of gender "Other" and repeated rows are dropped, which leaves 63,247 records, 11.1% positive. Gender and smoking history are not used as model inputs.
- **No leakage from preprocessing.** Scaling and SMOTE are fitted inside each training fold. Oversampling before cross-validation would place synthetic neighbours of training points in the validation folds.
- **Model selection.** Logistic regression, random forest, AdaBoost, XGBoost and LightGBM are compared by PR-AUC on the training part only.
- **Baseline.** A rule without training: positive when HbA1c is above 6.6 or glucose is above 200.
- **Explanation.** Tree SHAP values in log-odds, for the whole test set and for single profiles.

## Results

### The label can be read from the laboratory values

![Share of diabetes for each combination of HbA1c and glucose](assets/lab_heatmap.png)

*Cleaned records. White cells have no records.*

| Zone (all 100,000 records) | Records | With diabetes |
|---|---:|---:|
| HbA1c below 5.7 or glucose below 126, and neither above its upper limit | 54,392 | 0% |
| Mixed | 39,921 | 7.0% |
| HbA1c above 6.6 or glucose above 200 | 5,687 | 100% |

Each of the two variables takes only 18 distinct values, and the borders have no exceptions. Real measurements do not look like this, so the data are probably synthetic or heavily processed.

### The model barely improves on the rule

Test set of 12,650 records, 1,407 of them positive. Precision and recall refer to the diabetes class.

| Model | Accuracy | Precision | Recall | PR-AUC |
|---|---:|---:|---:|---:|
| Always "no diabetes" | 0.889 | – | 0.000 | – |
| Two-threshold rule | 0.963 | 1.000 | 0.667 | – |
| LightGBM, threshold 0.5 | 0.964 | 0.984 | 0.684 | 0.888 |
| LightGBM, threshold 0.23 | 0.947 | 0.745 | 0.797 | 0.888 |
| LightGBM with SMOTE, threshold 0.5 | 0.956 | 0.833 | 0.756 | 0.886 |
| LightGBM without HbA1c and glucose | 0.891 | 0.610 | 0.061 | 0.341 |

![Precision-recall curves with and without laboratory values](assets/precision_recall.png)

- An accuracy of 96% sounds strong, but the rule gets the same. At the default threshold the model misses 445 of the 1,407 positives.
- What the model adds is a ranking in the mixed zone. There it reaches a ROC AUC of 0.804 and a PR-AUC of 0.313, where 9.2% of the records are positive: better than chance, far from a reliable prediction.
- SMOTE trades precision for recall, which moving the threshold also does. It does not improve the PR-AUC, and it makes the probabilities less accurate (Brier score 0.037 against 0.029). The final model does not use it.

The threshold of 0.23 was chosen on the training part, by cross-validation, to reach a recall of 0.80.

### What the model uses

![SHAP values of HbA1c, glucose and age](assets/shap_by_value.png)

SHAP shows the same steps at the same limits. Age is the next variable in importance, followed by BMI. These values describe the model and this dataset. They do not say what causes diabetes.

### The app

![App page to explore the dataset](assets/app_explore.png)

Three pages: explore the data with filters, score a profile with its explanation, and see how precision and recall change with the decision threshold.

### Limitations

- The origin of the data is not documented in enough detail to support any clinical claim, and no external dataset was tested.
- The label is a current diagnosis, so the score does not predict future diabetes.
- Dropping the records without smoking history raises the share of positives from 8.5% to 11.1%, because diabetes is rarer among them (4.1%). The results apply to the cleaned data.
- Records have no patient identifier, so it is impossible to check that nobody appears twice.

## Repository structure

```
diabetes_explorer/   package: data, model, explain, plots
app/                 Streamlit app (main.py and three pages)
notebooks/           data exploration; modelling and explanation, with outputs
scripts/             all experiments (writes aggregates only)
results/             metrics.json, the source of the numbers above
tests/               tests of the package and the app on synthetic records
assets/              figures used in this README
```

## Getting started

Download the [Diabetes prediction dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) from Kaggle and place `diabetes_prediction_dataset.csv` in `data/`, or point the environment variable `DIABETES_CSV` to it. The file is not included here.

```bash
pip install -r requirements.txt
streamlit run app/main.py              # trains the model on first use, in seconds
python -m scripts.run_experiments      # about two minutes
pytest                                 # needs no data
```

## Tech stack

Python, pandas, scikit-learn, LightGBM, XGBoost, imbalanced-learn, SHAP, Streamlit, Plotly, Matplotlib, pytest, Jupyter.

## References

- M. Mustafa. *Diabetes prediction dataset.* [Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset).
- S. M. Lundberg et al. *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2020.
- N. V. Chawla et al. *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research, 2002.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS, 2017.
