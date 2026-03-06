"""
app.py  –  AI-Powered Local Service Recommendation System
----------------------------------------------------------
Run with:  streamlit run app.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Local Service Recommender",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH    = "data/workers.csv"
RF_MODEL     = "models/rf_pipeline.joblib"
DL_MODEL     = "models/dl_model.keras"
DL_SCALER    = "models/dl_scaler.joblib"
DL_ENCODER   = "models/dl_label_encoder.joblib"

SERVICE_ICONS = {
    "Electrician": "⚡",
    "Plumber":     "🔩",
    "Mechanic":    "🔧",
    "Carpenter":   "🪚",
}

STAR_MAP = {5: "⭐⭐⭐⭐⭐", 4: "⭐⭐⭐⭐", 3: "⭐⭐⭐", 2: "⭐⭐", 1: "⭐"}


# ── Loaders (cached) ───────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_rf_model():
    return joblib.load(RF_MODEL)


@st.cache_resource
def load_dl_assets():
    import tensorflow as tf
    model   = tf.keras.models.load_model(DL_MODEL)
    scaler  = joblib.load(DL_SCALER)
    encoder = joblib.load(DL_ENCODER)
    return model, scaler, encoder


# ── Prediction helpers ─────────────────────────────────────────────────────────
def predict_rf(pipeline, df: pd.DataFrame) -> np.ndarray:
    """Return RF suitability scores for each row in df."""
    features = ["service_type", "experience_yrs", "rating",
                "price_per_hr", "distance_km", "completed_jobs", "available"]
    return pipeline.predict(df[features])


def predict_dl(model, scaler, encoder, df: pd.DataFrame) -> np.ndarray:
    """Return DL suitability scores for each row in df."""
    num_cols = ["experience_yrs", "rating", "price_per_hr",
                "distance_km", "completed_jobs", "available"]
    df2 = df.copy()
    df2["service_type_enc"] = encoder.transform(df2["service_type"])
    X = df2[num_cols + ["service_type_enc"]].values.astype(np.float32)
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled, verbose=0).flatten()


# ── UI helpers ─────────────────────────────────────────────────────────────────
def stars(rating: float) -> str:
    full = int(round(rating))
    return STAR_MAP.get(full, "⭐" * full)


def availability_badge(val: int) -> str:
    return "🟢 Available" if val == 1 else "🔴 Unavailable"


def render_worker_card(rank: int, row: pd.Series, score: float):
    icon  = SERVICE_ICONS.get(row["service_type"], "🛠️")
    color = ["#1f77b4", "#2ca02c", "#ff7f0e"][rank - 1]  # blue / green / orange

    with st.container():
        st.markdown(
            f"""
            <div style="
                border-left: 6px solid {color};
                background: #f8f9fa;
                border-radius: 8px;
                padding: 18px 22px;
                margin-bottom: 16px;
                box-shadow: 0 2px 6px rgba(0,0,0,.08);
            ">
                <h3 style="margin:0; color:{color};">
                    #{rank} &nbsp; {icon} {row['name']}
                </h3>
                <p style="margin:4px 0 10px; color:#555;">
                    {row['service_type']} &nbsp;|&nbsp; {availability_badge(row['available'])}
                </p>
                <table style="width:100%; border-collapse:collapse; font-size:0.95rem;">
                    <tr>
                        <td>⭐ <b>Rating</b></td>
                        <td>{row['rating']} / 5.0 &nbsp; {stars(row['rating'])}</td>
                        <td>💰 <b>Price</b></td>
                        <td>${row['price_per_hr']}/hr</td>
                    </tr>
                    <tr>
                        <td>📅 <b>Experience</b></td>
                        <td>{row['experience_yrs']} yrs</td>
                        <td>📍 <b>Distance</b></td>
                        <td>{row['distance_km']} km</td>
                    </tr>
                    <tr>
                        <td>✅ <b>Jobs Done</b></td>
                        <td>{row['completed_jobs']}</td>
                        <td>🤖 <b>AI Score</b></td>
                        <td><b style="color:{color};">{score:.1f} / 100</b></td>
                    </tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Main app ───────────────────────────────────────────────────────────────────
def main():
    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center; padding: 10px 0 20px;">
            <h1 style="font-size:2.4rem; margin:0;">🔧 AI Local Service Recommender</h1>
            <p style="color:#666; font-size:1.1rem;">
                Find the best local professionals — powered by Machine Learning & Deep Learning
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar ─────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("🔍 Search Preferences")
        st.markdown("---")

        service_type = st.selectbox(
            "🛠️ Service Type",
            options=list(SERVICE_ICONS.keys()),
            index=0,
        )

        max_price = st.slider(
            "💰 Max Price ($/hr)",
            min_value=15, max_value=150, value=80, step=5,
        )

        max_distance = st.slider(
            "📍 Max Distance (km)",
            min_value=1, max_value=50, value=20, step=1,
        )

        min_rating = st.select_slider(
            "⭐ Min Rating",
            options=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            value=3.5,
        )

        available_only = st.checkbox("🟢 Available workers only", value=True)

        model_choice = st.radio(
            "🤖 AI Engine",
            options=["Random Forest (ML)", "Neural Network (DL)", "Both (compare)"],
            index=0,
        )

        st.markdown("---")
        find_btn = st.button("🔎 Find Top Workers", use_container_width=True,
                             type="primary")

    # ── Load assets ─────────────────────────────────────────────────────────────
    data_ok, rf_ok, dl_ok = True, True, True

    try:
        df = load_data()
    except FileNotFoundError:
        st.error("❌  Dataset not found. Run `python generate_dataset.py` first.")
        return

    try:
        rf_pipeline = load_rf_model()
    except FileNotFoundError:
        st.warning("⚠️  Random Forest model not found. Run `python train_model.py`.")
        rf_ok = False

    try:
        dl_model, dl_scaler, dl_encoder = load_dl_assets()
    except Exception:
        st.warning("⚠️  Deep learning model not found. Run `python train_deep_model.py`.")
        dl_ok = False

    # ── Overview metrics ─────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👷 Total Workers", len(df))
    col2.metric("🟢 Available",     int(df["available"].sum()))
    col3.metric("⭐ Avg Rating",    f"{df['rating'].mean():.2f}")
    col4.metric("💼 Service Types", df["service_type"].nunique())

    st.markdown("---")

    # ── Search & Recommend ───────────────────────────────────────────────────────
    if find_btn:
        # Filter candidates
        mask = (
            (df["service_type"]  == service_type)
            & (df["price_per_hr"] <= max_price)
            & (df["distance_km"]  <= max_distance)
            & (df["rating"]       >= min_rating)
        )
        if available_only:
            mask &= df["available"] == 1

        candidates = df[mask].copy().reset_index(drop=True)

        if candidates.empty:
            st.warning("😕  No workers match your criteria. Try relaxing the filters.")
            return

        st.success(f"✅  Found **{len(candidates)}** matching workers. Ranking with AI…")

        # ── RF predictions ────────────────────────────────────────────────────────
        if rf_ok and model_choice in ("Random Forest (ML)", "Both (compare)"):
            candidates["rf_score"] = predict_rf(rf_pipeline, candidates)

        # ── DL predictions ────────────────────────────────────────────────────────
        if dl_ok and model_choice in ("Neural Network (DL)", "Both (compare)"):
            candidates["dl_score"] = predict_dl(dl_model, dl_scaler, dl_encoder, candidates)

        # ── Display results ───────────────────────────────────────────────────────
        tabs = []
        if model_choice in ("Random Forest (ML)", "Both (compare)") and rf_ok:
            tabs.append("🌲 Random Forest")
        if model_choice in ("Neural Network (DL)", "Both (compare)") and dl_ok:
            tabs.append("🧠 Neural Network")
        if model_choice == "Both (compare)" and rf_ok and dl_ok:
            tabs.append("📊 Comparison")

        if not tabs:
            st.error("No model available. Please train models first.")
            return

        rendered_tabs = st.tabs(tabs)
        tab_idx = 0

        if "🌲 Random Forest" in tabs:
            with rendered_tabs[tab_idx]:
                st.subheader(f"🌲 Top 3 Workers — Random Forest")
                top3 = candidates.nlargest(3, "rf_score").reset_index(drop=True)
                for i, row in top3.iterrows():
                    render_worker_card(i + 1, row, row["rf_score"])
                with st.expander("📋 All matching workers (RF-ranked)"):
                    show_cols = ["name", "service_type", "rating", "price_per_hr",
                                 "distance_km", "experience_yrs", "completed_jobs",
                                 "available", "rf_score"]
                    st.dataframe(
                        candidates.sort_values("rf_score", ascending=False)[show_cols]
                        .rename(columns={"rf_score": "AI Score"})
                        .reset_index(drop=True),
                        use_container_width=True,
                    )
            tab_idx += 1

        if "🧠 Neural Network" in tabs:
            with rendered_tabs[tab_idx]:
                st.subheader(f"🧠 Top 3 Workers — Neural Network")
                top3 = candidates.nlargest(3, "dl_score").reset_index(drop=True)
                for i, row in top3.iterrows():
                    render_worker_card(i + 1, row, row["dl_score"])
                with st.expander("📋 All matching workers (DL-ranked)"):
                    show_cols = ["name", "service_type", "rating", "price_per_hr",
                                 "distance_km", "experience_yrs", "completed_jobs",
                                 "available", "dl_score"]
                    st.dataframe(
                        candidates.sort_values("dl_score", ascending=False)[show_cols]
                        .rename(columns={"dl_score": "AI Score"})
                        .reset_index(drop=True),
                        use_container_width=True,
                    )
            tab_idx += 1

        if "📊 Comparison" in tabs:
            with rendered_tabs[tab_idx]:
                st.subheader("📊 RF vs Neural Network — Score Comparison")
                import plotly.graph_objects as go

                comp = candidates[["name", "rf_score", "dl_score"]].copy()
                comp = comp.sort_values("rf_score", ascending=False).head(10)

                fig = go.Figure()
                fig.add_trace(go.Bar(name="Random Forest", x=comp["name"],
                                     y=comp["rf_score"], marker_color="#1f77b4"))
                fig.add_trace(go.Bar(name="Neural Network", x=comp["name"],
                                     y=comp["dl_score"], marker_color="#ff7f0e"))
                fig.update_layout(
                    barmode="group",
                    title="Top-10 workers — RF vs DL scores",
                    xaxis_tickangle=-30,
                    height=420,
                    legend=dict(orientation="h", y=1.1),
                )
                st.plotly_chart(fig, use_container_width=True)

                corr = comp[["rf_score", "dl_score"]].corr().iloc[0, 1]
                st.info(f"📐 Pearson correlation between RF & DL scores: **{corr:.3f}**")

    else:
        # ── Welcome / instructions ─────────────────────────────────────────────
        st.markdown(
            """
            ### 👋 Welcome!
            Use the sidebar to set your preferences and click **Find Top Workers**.

            #### How it works
            1. **Filter** workers by service type, price, distance, and rating.
            2. The **AI engine** scores all matching candidates.
            3. The **Top 3** best-fit workers are displayed with detailed cards.

            #### Models available
            | Model | Algorithm | Use case |
            |---|---|---|
            | 🌲 Random Forest | Ensemble of decision trees | Fast, interpretable |
            | 🧠 Neural Network | 3-layer MLP + BatchNorm | Higher capacity |

            > 💡 Run both and compare results in the **Comparison** tab!
            """,
        )

        # Dataset overview chart
        if "df" in dir():
            st.markdown("#### 📊 Dataset Overview")
            c1, c2 = st.columns(2)
            with c1:
                svc_counts = df["service_type"].value_counts().reset_index()
                svc_counts.columns = ["Service", "Count"]
                st.bar_chart(svc_counts.set_index("Service"))
            with c2:
                rating_dist = df.groupby(df["rating"].round(0))["worker_id"].count()
                st.bar_chart(rating_dist)

    # ── Footer ──────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#999; font-size:0.85rem;'>"
        "AI-Powered Local Service Recommender · Built with Streamlit, scikit-learn & TensorFlow"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
