"""Small Streamlit interface for the HP-EGR experiment."""
import pandas as pd
import streamlit as st
from diesel_egr.data import make_demo_data, validate_frame
from diesel_egr.modeling import fit_experiment

st.set_page_config(page_title="Diesel EGR Monitor", layout="wide")
st.title("Diesel HP-EGR Condition Monitoring")
st.caption("Research prototype. Demo signals are synthetic, not operational engine measurements.")
upload = st.sidebar.file_uploader("Upload CSV with the documented schema", type=["csv"])
seed = st.sidebar.number_input("Random seed", 0, 100000, 42)
try:
    data = validate_frame(pd.read_csv(upload)) if upload else make_demo_data(seed=int(seed))
    with st.spinner("Engineering causal features and evaluating on held-out runs..."):
        result = fit_experiment(data, seed=int(seed))
    a, b, c = st.columns(3)
    a.metric("Macro F1", f"{result['macro_f1']:.3f}")
    b.metric("Train runs", result["train_run_count"])
    c.metric("Held-out runs", result["test_run_count"])
    st.subheader("Class-wise metrics")
    st.dataframe(pd.DataFrame(result["classification_report"]).T, use_container_width=True)
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(result["confusion_matrix"], index=result["labels"], columns=result["labels"]))
    st.subheader("Held-out run predictions")
    st.dataframe(result["predictions"].head(500), use_container_width=True)
    st.info(f"Healthy-only Isolation Forest — precision {result['anomaly_precision']:.3f}; recall {result['anomaly_recall']:.3f}. Thresholds are not safety-certified.")
except Exception as exc:
    st.error(str(exc))
