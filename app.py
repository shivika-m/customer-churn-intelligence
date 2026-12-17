"""Streamlit interface for the Python 3.11 Telco churn project."""
import json
import os

import joblib
import pandas as pd
import requests
import streamlit as st

from src.data import ADDONS, CHOICES, ROOT, clean_inputs
from src.explain import explain
from src.predict import score_customers
from src.retention import ai_ideas, local_ideas

st.set_page_config(page_title="Retention desk", layout="wide")

REPORTS = ROOT / "reports"
FOREST = "#284631"
CLAY = "#a6492b"

# Keep the visual system in this one file so future UI changes are easy to make.
st.html("""
<style>
:root {
  --paper: #faf8f1;
  --ink: #252c22;
  --forest: #284631;
  --line: #dcd9ca;
  --clay: #a6492b;
}

[data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--paper);
  color: var(--ink);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
  max-width: 1200px;
  padding: 2.2rem clamp(1.15rem, 3.3vw, 3.5rem) 2.5rem;
}
[data-testid="stSidebar"] {
  background: #efece1;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebarContent"] { padding-top: .8rem; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 5px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  width: 100%;
  padding: 8px 12px;
  border-radius: 5px;
  color: var(--ink);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: #dae2d1;
  box-shadow: inset 3px 0 var(--forest);
  font-weight: 650;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
  position: absolute;
  opacity: 0;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:focus-within {
  outline: 2px solid var(--forest);
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 0 0 27px;
  color: var(--forest);
}
.brand-mark {
  display: flex;
  gap: 3px;
  align-items: center;
  height: 36px;
  width: 35px;
  transform: skew(-10deg);
}
.brand-mark i { width: 7px; background: var(--forest); height: 15px; }
.brand-mark i:nth-child(2) { height: 31px; }
.brand-mark i:last-child { height: 23px; }
.brand strong {
  font: 600 1.55rem/1 Georgia, serif;
  letter-spacing: -.05em;
}
.source-note {
  border-top: 1px solid var(--line);
  margin-top: 26px;
  padding-top: 15px;
  color: #505747;
  font-size: .82rem;
}
.source-note strong {
  display: block;
  font-size: .68rem;
  letter-spacing: .09em;
  text-transform: uppercase;
  margin-bottom: 4px;
}

h1, [data-testid="stHeadingWithActionElements"] h1 {
  font-family: Georgia, 'Times New Roman', serif;
  font-size: clamp(2.55rem, 4vw, 3.7rem);
  font-weight: 500;
  letter-spacing: -.045em;
  line-height: 1.14;
  color: var(--ink);
  margin: .35rem 0 .45rem !important;
  padding: 0;
}
h2, h3, [data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3 {
  color: var(--ink);
  font-family: Georgia, serif;
  font-size: 1.58rem;
  font-weight: 500;
  letter-spacing: -.025em;
  line-height: 1.27;
  margin: .85rem 0 .7rem !important;
}
[data-testid="stMarkdownContainer"] p {
  color: #535b4d;
  line-height: 1.55;
  margin-bottom: .85rem;
}
.kicker { margin-bottom: .2rem; line-height: 1.5; }
[data-testid="stExpander"] details {
  border-color: var(--line);
  border-radius: 7px;
  background: #fffdf7;
}
[data-testid="stBaseButton-primary"] {
  background: var(--forest) !important;
  border: 1px solid var(--forest) !important;
  color: #ffffff !important;
  min-height: 3rem;
  padding: .2rem 1.35rem;
  border-radius: 6px;
  font-weight: 650;
  box-shadow: 0 2px 0 rgba(37, 44, 34, .12);
}
[data-testid="stBaseButton-primary"] * {
  color: #ffffff !important;
  opacity: 1 !important;
}
[data-testid="stBaseButton-primary"]:hover {
  background: #385b40 !important;
  border-color: #385b40 !important;
  color: #ffffff !important;
}
[data-testid="stBaseButton-primary"]:focus-visible {
  outline: 3px solid #c9a66b !important;
  outline-offset: 2px;
}
[data-testid="stMetricValue"] {
  font-family: Georgia, serif;
  letter-spacing: -.05em;
}
[data-testid="stMetric"] {
  padding: 12px 15px;
  border: 1px solid var(--line);
  background: #f2efe4;
  border-radius: 7px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--line);
  border-radius: 7px;
}
[data-testid="stFileUploader"] section {
  background: #fffdf7;
  border-color: var(--line);
}

.kicker {
  color: #5e6753;
  font-size: .71rem;
  font-weight: 750;
  letter-spacing: .13em;
  text-transform: uppercase;
}
.intro { margin: .1rem 0 .55rem; color: #535b4d; }
.note { font-size: .83rem; color: #555e4c; margin: 0 0 10px; }
.factor { padding: 9px 0 11px; border-top: 1px solid var(--line); }
.factor-line { display: flex; align-items: baseline; gap: 7px; }
.factor-name { font-weight: 650; color: var(--ink); }
.factor-value { color: #59614f; font-size: .85rem; }
.effect {
  margin-left: auto;
  font: 600 .84rem/1.2 monospace;
  white-space: nowrap;
}
.up { color: #9b4326; }
.down { color: #335a3c; }
.bar { height: 4px; background: #e9e5d8; margin-top: 7px; border-radius: 8px; }
.bar span { display: block; height: 100%; border-radius: 8px; }
.action {
  padding: 14px 0;
  border-top: 1px solid var(--line);
  display: flex;
  gap: 11px;
  line-height: 1.48;
  color: var(--ink);
}
.action:before {
  content: "";
  width: 5px;
  min-width: 5px;
  height: 16px;
  margin-top: 4px;
  background: #849773;
  border-radius: 3px;
}

/* Keep scroll gestures natural while preventing nested-panel overscroll. */
html, body, [data-testid="stMain"], [data-testid="stSidebarContent"] {
  overscroll-behavior-y: none;
}
[data-testid="stMainBlockContainer"] { padding-bottom: 1rem; }

@media (min-width: 1050px) {
  [data-testid="stMainBlockContainer"] { padding-top: 2rem; }
  [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: .8rem; }
  [data-testid="stMainBlockContainer"] { padding-top: 2.4rem; }
  .factor { padding: 6px 0; }
  .bar { height: 3px; margin-top: 4px; }
  .note { margin-bottom: 2px; }
  .action { padding: 10px 0; }
}
@media (min-width: 1050px) and (max-height: 820px) {
  [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: .35rem; }
  h1, [data-testid="stHeadingWithActionElements"] h1 { font-size: 2.55rem; }
  h2, h3, [data-testid="stHeadingWithActionElements"] h3 { margin-top: .75rem !important; }
  .factor { padding: 4px 0; }
}
@media (max-width: 700px) {
  [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
  h1, [data-testid="stHeadingWithActionElements"] h1 { font-size: 2.45rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    min-width: 100% !important;
    flex: 1 1 100% !important;
  }
  .factor-line { flex-wrap: wrap; }
}
</style>
""")


@st.cache_resource
def load_artifacts():
    model_bundle = joblib.load(ROOT / "models/churn.joblib")
    result_data = json.loads((REPORTS / "results.json").read_text())
    return model_bundle, result_data


bundle, results = load_artifacts()
model = bundle["model"]
cutoff = bundle["threshold"]


def single_customer():
    st.markdown('<div class="kicker">Account assessment</div>', unsafe_allow_html=True)
    st.title("Customer review")
    st.write("Enter an account's billing and service details to estimate its churn risk.")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Billing & account")
        row = {
            "tenure": st.number_input("Months as a customer", min_value=0, value=3),
            "MonthlyCharges": st.number_input("Monthly charges", min_value=0.0, value=79.0),
            "TotalCharges": st.number_input("Total charges to date", min_value=0.0, value=237.0),
        }
        for name, label in [
            ("Contract", "Contract"),
            ("PaymentMethod", "Payment method"),
            ("PaperlessBilling", "Paperless billing"),
        ]:
            row[name] = st.selectbox(label, CHOICES[name])

    with right:
        st.subheader("Services")
        row["InternetService"] = st.selectbox(
            "Internet service", CHOICES["InternetService"], index=1
        )
        row["PhoneService"] = st.selectbox("Phone service", CHOICES["PhoneService"])
        row["MultipleLines"] = "No phone service"
        if row["PhoneService"] == "Yes":
            row["MultipleLines"] = st.selectbox("Multiple phone lines", ["No", "Yes"])

        labels = dict(zip(
            ADDONS,
            ["Online security", "Online backup", "Device protection", "Tech support",
             "Streaming TV", "Streaming movies"],
        ))
        if row["InternetService"] == "No":
            row.update(dict.fromkeys(ADDONS, "No internet service"))
        else:
            selected = st.multiselect("Included internet add-ons", list(labels.values()))
            for name, label in labels.items():
                row[name] = "Yes" if label in selected else "No"

    if st.button("Predict churn", type="primary", use_container_width=True):
        st.session_state["review"] = row.copy()
        st.session_state.pop("ai_text", None)

    if st.session_state.get("review") != row:
        return

    customer = clean_inputs(pd.DataFrame([row]))
    score = score_customers(model, customer, cutoff).iloc[0]
    effects, _, unit = explain(model, bundle["background"], customer)
    effects = effects.iloc[0]

    st.divider()
    a, b = st.columns(2)
    a.metric("Estimated churn probability", f"{score.churn_probability:.1%}")
    b.metric("Risk group", score.risk_group)
    st.caption(
        f"Higher risk starts at {cutoff:.1%}. Scores reflect patterns in the IBM sample."
    )

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("What shaped this score?")
        order = effects.abs().nlargest(6).index
        table = pd.DataFrame({
            "Field": order,
            "Customer value": [str(row[field]) for field in order],
            "SHAP effect": effects[order].round(3).to_numpy(),
        })
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(
            f"Positive values push the score up from its reference level. "
            f"Negative values push it down. Units are {unit}."
        )

    with b:
        st.subheader("Retention ideas")
        st.caption("Rule-based suggestions for a conversation.")
        for idea in local_ideas(effects):
            st.write("• " + idea)

        if os.getenv("OPENAI_API_KEY"):
            st.caption(
                "Generate a draft with OpenAI using the score and up to three "
                "service or billing factors."
            )
            if st.button("Generate AI suggestions"):
                try:
                    st.session_state["ai_text"] = ai_ideas(
                        row, score.churn_probability, score.risk_group, effects, unit
                    )
                except (requests.RequestException, ValueError):
                    st.warning(
                        "AI suggestions are unavailable. Check the API key, model access "
                        "and connection. The rule-based ideas above are available."
                    )
            if st.session_state.get("ai_text"):
                st.markdown("**AI-generated suggestions**")
                st.text(st.session_state["ai_text"])
        else:
            st.caption("Set OPENAI_API_KEY to enable optional AI suggestions.")


def batch_review():
    st.markdown('<div class="kicker">Portfolio assessment</div>', unsafe_allow_html=True)
    st.title("Batch scoring")
    st.write(
        "Upload one customer per row. Use the example CSV for the required "
        "column names and formats."
    )
    st.download_button(
        "Download example CSV",
        (ROOT / "data/example_batch.csv").read_bytes(),
        "example_batch.csv",
        mime="text/csv",
    )
    source = st.file_uploader("Customer CSV", type=["csv"])
    use_example = st.checkbox("Try the included example", disabled=source is not None)
    if source is None and not use_example:
        return

    try:
        data = pd.read_csv(
            source if source is not None else ROOT / "data/example_batch.csv",
            dtype=str,
            keep_default_na=False,
        )
        scores = score_customers(model, data, cutoff)
    except (ValueError, UnicodeError) as error:
        st.error(str(error))
        return

    st.subheader("Scored customers")
    st.caption(
        f"{len(scores):,} customers · "
        f"{(scores.risk_group == 'Higher').sum():,} in the higher-risk group"
    )
    st.dataframe(scores, hide_index=True, use_container_width=True)
    st.download_button(
        "Download predictions",
        scores.to_csv(index=False),
        "churn_predictions.csv",
        "text/csv",
    )


def dashboard():
    st.markdown('<div class="kicker">Performance & insights</div>', unsafe_allow_html=True)
    st.title("Model dashboard")
    st.write(
        "Explore the IBM sample and see how the selected model performed "
        "on held-out customers."
    )
    raw = pd.read_csv(ROOT / "data/telco.csv")

    a, b, c = st.columns(3)
    a.metric("Customers in sample", f"{len(raw):,}")
    b.metric("Observed churn", f"{raw.Churn.eq('Yes').mean():.1%}")
    c.metric("Test ROC-AUC", f"{results['metrics']['roc_auc']:.3f}")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Historical churn")
        st.bar_chart(
            raw.Churn.value_counts().rename(index={"No": "Stayed", "Yes": "Churned"}),
            color=FOREST,
            y_label="Customers",
        )
    with right:
        st.subheader("Predicted test risk")
        st.bar_chart(
            pd.Series(results["test_risk_counts"], name="Customers"),
            color=CLAY,
            y_label="Customers",
        )

    st.subheader("What drives predictions?")
    importance = pd.read_csv(REPORTS / "global_shap.csv").head(8)
    st.bar_chart(
        importance,
        x="feature",
        y="mean_absolute_shap",
        horizontal=True,
        sort="-mean_absolute_shap",
        color=FOREST,
        x_label="Mean absolute SHAP effect",
    )
    st.caption(
        f"Average effect size across 200 held-out customers, in {results['shap_unit']}."
    )

    st.subheader("Held-out evaluation")
    st.write(
        f"{results['winner']} · {results['test_rows']:,} customers · "
        f"{cutoff:.1%} decision threshold"
    )
    st.dataframe(
        pd.DataFrame([results["metrics"]]).round(3),
        hide_index=True,
        use_container_width=True,
    )
    cm = pd.DataFrame(
        results["confusion_matrix"],
        index=["Actually stayed", "Actually churned"],
        columns=["Predicted stay", "Predicted churn"],
    )
    st.table(cm)

    with st.expander("Compare the four models and explore the precision–recall curve"):
        st.caption(
            "Model selection used five-fold training ROC-AUC. Test metrics in this "
            "table use a common 0.50 cutoff."
        )
        st.dataframe(
            pd.read_csv(REPORTS / "comparison.csv").drop(columns="settings").round(3),
            hide_index=True,
            use_container_width=True,
        )
        curve = pd.read_csv(REPORTS / "precision_recall.csv")
        st.scatter_chart(curve, x="recall", y="precision", size=10, color=FOREST)


# Sidebar navigation
st.sidebar.markdown(
    """
    <div class="brand">
      <div class="brand-mark"><i></i><i></i><i></i></div>
      <strong>Retention desk</strong>
    </div>
    """,
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Workspace",
    ["Customer review", "Batch scoring", "Model dashboard"],
)
st.sidebar.markdown(
    '<div class="source-note"><strong>Data source</strong>IBM Telco Customer Churn</div>',
    unsafe_allow_html=True,
)

if page == "Customer review":
    single_customer()
elif page == "Batch scoring":
    batch_review()
else:
    dashboard()
