# Customer Churn Prediction & Retention Intelligence System

Use an IBM telecom customer record to answer three questions. How likely is this customer to leave? Which account details pushed the model's score up or down? What could a retention team ask the customer about?

The dataset, trained model and results are included. You can open the app before learning how to train a model. An API key is optional.

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=for-the-badge)](https://customer-churn-intelligence-sm.streamlit.app/)

**Live Demo:** https://customer-churn-intelligence-sm.streamlit.app/

## Tech Stack

| Category | Technology |
| --- | --- |
| Programming Language | Python 3.11 |
| Frontend / UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Model Storage | Joblib |
| Data Visualization | Streamlit Charts |
| API Integration | OpenAI API (Optional) |
| HTTP Requests | Requests |
| Dataset | IBM Telco Customer Churn |
| Development Environment | VS Code |
| Version Control | Git & GitHub |
| Deployment | Streamlit Community Cloud |

## Run the app on Windows

1. Extract this ZIP into a new folder. This edition uses your existing 64-bit Python **3.11** installation.
2. Open the extracted folder that contains `app.py` in VS Code. Choose **Terminal → New Terminal**.
3. Run these commands one at a time. Installing the packages requires internet access the first time.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Keep the terminal open while using the app. Press Ctrl+C to stop. To start it again, run just the last command.

On macOS or Linux, the corresponding commands are:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Your first five minutes

1. In **Customer review**, keep the sample account and click **Predict churn**. Read the estimated probability and the six fields with the largest effects. A positive SHAP value pushes the prediction toward churn.
2. Change **Contract** to **Two year** and click **Predict churn** again. Compare the probability and the contract's effect. This experiment shows how the model responds to your edit. An actual contract offer would need separate testing.
3. Open **Batch scoring** and tick **Try the included example**. Download the predictions. To score your own rows, download the example CSV, edit it and upload it. Keep the 15 feature columns and their names. An optional customerID carries through to the download. Extra columns, including Churn, are ignored. Errors identify the first invalid customer row, counting from 1 after the header.
4. In **Model dashboard**, compare observed churn in the full dataset with predicted risk on the test split. The confusion matrix tells you how many customers were correctly flagged, missed or flagged unnecessarily.

## Learn the project in order

The three notebooks contain explanations, runnable code and saved outputs. VS Code with the Jupyter extension can display them. To run cells, install `ipykernel` in the project environment and select the same Python interpreter as the notebook kernel. If you prefer Jupyter in your browser, run the following in the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install notebook ipykernel
.\.venv\Scripts\python.exe -m notebook
```

| Start here | What to look for |
| --- | --- |
| `notebooks/01_explore_customers.ipynb` | Inspect raw rows, missing values and duplicates. Compare churn by tenure, contract, payment method and charges. |
| `notebooks/02_prepare_the_data.ipynb` | Follow one row through cleaning, imputation, one-hot encoding and scaling. |
| `notebooks/03_compare_and_explain.ipynb` | Compare four classifiers, explore the cutoff, then reconstruct one prediction from SHAP. |
| `src/data.py` | Read the input rules and see exactly which fields enter the model. |
| `src/train.py` | Find the split, five-fold search, cutoff selection and saved reports. |
| `src/predict.py`, `src/explain.py` | See how the same fitted pipeline scores one or many customers and explains the results. |
| `src/retention.py`, `app.py` | Follow the model output into suggestions and the three Streamlit screens. |

## What the model learned

The supplied file contains **7,043 customers**. **1,869 churned (26.5%)**. No customer ID repeats. All 11 blank total charges occur at zero tenure. We assign those accounts zero accumulated charges. If a batch contains an older account with a blank total, the pipeline fills it with the training median.

We use 15 service and billing features, including tenure, plan, add-ons and charges. Personal demographics and customer IDs are excluded from the model. We reserve 1,409 customers for the final test and use 5,634 for training. Stratification keeps the churn rate similar across splits. The dataset is a snapshot with no reliable date for a future prediction window.

**Model selection.** Each model gets five-fold cross-validation on the training split. Preprocessing is fitted separately in each fold. The search compares regularisation or tree settings and tries balanced weights for the three scikit-learn models. We select the highest mean validation ROC-AUC, then choose a classification cutoff using out-of-fold training probabilities. The holdout is opened after both choices.

| Model | Training CV ROC-AUC | Test ROC-AUC | Test precision at 0.50 | Test recall at 0.50 | Test F1 at 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.846 | 0.841 | 0.638 | 0.545 | 0.588 |
| Decision Tree | 0.829 | 0.836 | 0.515 | 0.778 | 0.620 |
| Random Forest | 0.847 | 0.842 | 0.513 | 0.786 | 0.621 |
| XGBoost | 0.849 | 0.844 | 0.659 | 0.492 | 0.564 |

**Why the app uses 35.7%.** We chose the threshold that maximised training out-of-fold F1, a balance between precision and recall. On the test set, lowering XGBoost's cutoff from 50% to about 35.7% raised recall from 49.2% to 71.4%. Precision fell from 65.9% to 56.7%. The app uses the full-precision saved cutoff.

| Test result at the app cutoff | Predicted stay | Predicted churn |
| --- | ---: | ---: |
| Actually stayed | 831 | 204 |
| Actually churned | 107 | 267 |

The model found **267 of 374** churners. Of the **471** customers flagged, **267** churned. Accuracy was **77.9%**, F1 was **0.632**, and ROC-AUC was **0.844**. ROC-AUC measures how well the model ranks churners above customers who stayed across thresholds.

**What influenced scores?** Contract, tenure and internet service had the largest average absolute SHAP effects in a fixed sample of 200 held-out accounts. For one account, we sum one-hot contributions into their original fields. XGBoost effects are measured in log-odds. They describe the model's calculation. The dataset cannot tell us whether a particular retention action works.

## Optional AI suggestions

Rule-based suggestions and all predictions work locally. To use the separate AI feature, set your own OpenAI API key in the same terminal before starting the app. In PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux use `export OPENAI_API_KEY="your-api-key"` before starting Streamlit. The default model is `gpt-4o-mini`. Set `OPENAI_MODEL` if your account uses a different Chat Completions model. The app calls the API only when you click **Generate AI suggestions**. It sends the risk group, probability and up to three upward service or billing contributions with their values. Customer IDs and raw CSVs stay out of the request. A timeout or rejected API request leaves the local suggestions available. Keep the key out of project files. API usage is billed through your provider account.

## Reproduce the training and tests

From the extracted project folder on Windows:

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS/Linux replace the interpreter path with `.venv/bin/python`. Training regenerates `models/churn.joblib` and the reports with seed 42. Restart the app after retraining so it loads the new model. The test suite checks saved metrics, SHAP arithmetic, validation, single and batch consistency, app navigation and mocked API responses and failures.

## Run it on Streamlit Community Cloud

For a hosted demo, put the extracted project contents in a GitHub repository you control. Include `app.py`, `src/`, `data/`, `models/`, `reports/`, `.streamlit/config.toml` and `requirements.txt`. Review the dataset's sharing terms before making a public copy. In Streamlit Community Cloud, choose **Create app**, select the repository and branch, set the entry point to `app.py`, choose Python **3.11** under advanced settings, and deploy. For AI suggestions, add a top-level `OPENAI_API_KEY = "..."` in the host's secrets settings. The packaged app is ready for local use and has no public deployment URL.

[Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [OpenAI Chat Completions API](https://platform.openai.com/docs/api-reference/chat/create)

## Portfolio wording

“Built a customer churn app using IBM Telco data, compared four classifiers with five-fold cross-validation, and achieved 0.844 held-out ROC-AUC. Added individual and batch scoring, SHAP explanations and an optional LLM workflow for retention suggestions.”

Data source: the supplied IBM Telco Customer Churn file, originally named `WA_Fn-UseC_-Telco-Customer-Churn.csv`, is included as `data/telco.csv`. The six-row batch example uses replacement demo IDs.
