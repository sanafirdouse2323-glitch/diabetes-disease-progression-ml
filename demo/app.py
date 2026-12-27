"""Educational ML research demo for diabetes disease-progression regression.

Features:
- Point predictions with split-conformal marginal prediction intervals.
- Local feature attribution relative to the model-fitting subset.
- Exploratory subgroup error audit on the held-out benchmark test partition.

This application is not a diagnostic or clinical decision-support system.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from diabetes_ml.data import create_experiment_splits
from diabetes_ml.evaluation import (
    ConformalRegressor,
    ConformalizedQuantileRegressor,
    compute_patient_explanation,
    evaluate_subgroup_disparity,
)
from diabetes_ml.models import get_classical_models


@st.cache_resource
def load_trained_models():
    """Cache models and data splits for rapid interactive evaluation."""
    splits = create_experiment_splits(random_state=42)
    models = get_classical_models(random_state=42)

    # Keep calibration observations disjoint from model fitting.
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        splits.X_train,
        splits.y_train,
        test_size=0.20,
        random_state=42,
        shuffle=True,
    )

    conformal_models = {}
    for name, model in models.items():
        cr = ConformalRegressor(model, alpha=0.10)
        cr.fit_and_calibrate(
            X_fit,
            y_fit.values,
            X_cal,
            y_cal.values,
        )
        conformal_models[name] = cr

    cqr_point = get_classical_models(random_state=42)["Ridge"]
    cqr = ConformalizedQuantileRegressor(
        lower_estimator=GradientBoostingRegressor(
            loss="quantile", alpha=0.05, n_estimators=100, max_depth=3, random_state=42
        ),
        upper_estimator=GradientBoostingRegressor(
            loss="quantile", alpha=0.95, n_estimators=100, max_depth=3, random_state=42
        ),
        point_estimator=cqr_point,
        alpha=0.10,
    )
    cqr.fit_and_calibrate(X_fit, y_fit.values, X_cal, y_cal.values)
    models["Adaptive CQR (Quantile GBR)"] = cqr_point
    conformal_models["Adaptive CQR (Quantile GBR)"] = cqr

    return splits, models, conformal_models, X_fit, y_fit


def main():
    st.set_page_config(
        page_title="Diabetes Progression Research Demo",
        page_icon="🩺",
        layout="wide",
    )

    st.title("🩺 Diabetes Disease Progression: Educational ML Research Demo")
    st.markdown(
        """
        An educational machine-learning demonstration of **split-conformal prediction**
        and **local feature attribution** on a public benchmark. Inputs use the
        dataset's unstandardized source feature representation. This is not a
        diagnostic tool or a validated clinical decision system.
        """
    )

    splits, models, conformal_models, X_fit, y_fit = load_trained_models()
    feature_names = splits.feature_names
    ref_baseline = X_fit.mean().values

    # Sidebar: Model and Synthetic Feature Controls
    st.sidebar.header("⚙️ Configuration")
    selected_model_name = st.sidebar.selectbox(
        "Select Model",
        ["Ridge", "Linear Regression", "Lasso", "Random Forest", "Adaptive CQR (Quantile GBR)"],
        index=2,
        help="Select a regression estimator for this educational benchmark demonstration.",
    )

    st.sidebar.subheader("Synthetic Feature Profile")
    st.sidebar.caption(
        "Controls use the unstandardized source feature values and fitting-set "
        "ranges. The sex feature is rounded to a valid source code (1 or 2). "
        "These are illustrative inputs, not real patient measurements."
    )

    preset = st.sidebar.radio(
        "Load Preset Profile",
        ["Training-Set Reference Profile", "Illustrative Profile A", "Illustrative Profile B"],
        index=0,
    )
    if preset == "Illustrative Profile A":
        profile_values = X_fit.quantile(0.25)
    elif preset == "Illustrative Profile B":
        profile_values = X_fit.quantile(0.75)
    else:
        profile_values = X_fit.mean()

    feature_inputs = {}
    cols = st.sidebar.columns(2)
    for i, feat in enumerate(feature_names):
        col = cols[i % 2]
        lower = float(X_fit[feat].min())
        upper = float(X_fit[feat].max())
        value = float(profile_values[feat])
        if feat == "sex":
            # The source feature is encoded as 1 or 2; do not create an
            # intermediate sex code when using this illustrative control.
            value = float(round(value))
            step = 1.0
            label = "sex (coded source level)"
            display_format = "%.0f"
        else:
            step = 0.001 if feat == "s5" else 0.1
            value = float(np.clip(np.round(value / step) * step, lower, upper))
            label = feat
            display_format = "%.3f"
        feature_inputs[feat] = col.slider(
            label,
            min_value=lower,
            max_value=upper,
            value=value,
            step=step,
            format=display_format,
        )

    feature_vector = np.array([feature_inputs[f] for f in feature_names], dtype=np.float64)

    # Main Dashboard Tabs
    tab1, tab2, tab3 = st.tabs([
        "📊 Prediction & Conformal Interval",
        "🔍 Local Feature Attribution",
        "⚖️ Subgroup Error Audit",
    ])

    with tab1:
        st.subheader(f"Predictive Assessment: {selected_model_name}")

        cr = conformal_models[selected_model_name]
        feature_df = pd.DataFrame([feature_vector], columns=feature_names)
        intervals = cr.predict_interval(feature_df)
        pred_val = intervals.point_prediction[0]
        lower_bound = intervals.lower_bound[0]
        upper_bound = intervals.upper_bound[0]
        half_width = 0.5 * (upper_bound - lower_bound)

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Benchmark Target", f"{pred_val:.1f}")
        c2.metric("90% Conformal Lower Bound", f"{lower_bound:.1f}")
        c3.metric("90% Conformal Upper Bound", f"{upper_bound:.1f}")

        st.info(
            f"**90% split-conformal prediction interval:** **{lower_bound:.1f}** to "
            f"**{upper_bound:.1f}** (half-width: ±{half_width:.1f}). Under exchangeability, "
            "the procedure targets at least 90% marginal coverage across future observations. "
            "This is not a 90% probability statement about an individual observation."
        )

        # Describe the prediction against the benchmark target distribution only;
        # these labels are not clinical risk categories or treatment thresholds.
        q25, q75 = np.quantile(y_fit.to_numpy(dtype=float), [0.25, 0.75])
        st.caption("Position within the benchmark target distribution; not a clinical risk category.")
        if pred_val < q25:
            st.info("Prediction is below the benchmark training-set 25th percentile.")
        elif pred_val > q75:
            st.warning("Prediction is above the benchmark training-set 75th percentile.")
        else:
            st.success("Prediction is within the benchmark training-set interquartile range.")

    with tab2:
        st.subheader("🔍 Local Feature Attribution Breakdown")
        st.caption("How each input feature shifts this synthetic profile's prediction relative to the model-fitting reference baseline.")
        if selected_model_name == "Random Forest":
            st.caption("Random Forest values are one-feature-at-a-time perturbations; they can overlap and do not have to sum to the total prediction difference.")
        else:
            st.caption("For these linear models, the signed feature contributions sum to the difference from the reference-baseline prediction.")

        explanation_df = compute_patient_explanation(
            models[selected_model_name],
            feature_vector,
            feature_names,
            ref_baseline,
        )

        st.dataframe(
            explanation_df.rename(columns={
                "feature": "Feature",
                "patient_value": "Feature Value",
                "reference_value": "Reference Value",
                "deviation": "Deviation from Model-Fitting Mean",
                "contribution_to_progression": "Contribution to Predicted Score",
            }),
            use_container_width=True,
        )

        st.bar_chart(
            explanation_df.set_index("feature")["contribution_to_progression"],
            use_container_width=True,
        )

    with tab3:
        st.subheader("⚖️ Held-out Benchmark Subgroup Error Audit")
        st.markdown(
            """
            This exploratory audit compares errors across the two coded values of
            the benchmark's unstandardized `sex` source feature. These are dataset
            encodings, not a comprehensive demographic fairness assessment. The
            small-sample audit does not establish fairness.
            """
        )

        test_preds = models[selected_model_name].predict(splits.X_test)
        sex_fairness = evaluate_subgroup_disparity(
            splits.y_test,
            test_preds,
            splits.X_test["sex"],
            subgroup_name="Coded source sex-feature level",
        )

        fc1, fc2 = st.columns(2)
        fc1.metric("Exploratory MAE Ratio", f"{sex_fairness['mae_parity_ratio']:.3f}", "1.0 = perfect parity")
        fc2.metric("Max Subgroup MAE Disparity", f"{sex_fairness['max_mae_disparity']:.2f}")

        st.json(sex_fairness["subgroups"])


if __name__ == "__main__":
    main()
