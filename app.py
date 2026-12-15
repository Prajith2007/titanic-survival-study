"""Interactive Titanic Passenger Survival Study & ML Predictor Dashboard."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_cleaning import AGE_LABELS, clean_titanic_data, load_raw_titanic
from src.ml_models import train_and_evaluate_models

st.set_page_config(
    page_title="Titanic Passenger Survival Study",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main {
        background: radial-gradient(circle at top right, #0f2537 0%, #0b1120 50%, #060913 100%);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(6,214,160,0.18) 0%, rgba(56,189,248,0.16) 55%, rgba(168,85,247,0.16) 100%);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 1.3rem 1.7rem;
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF 0%, #38BDF8 50%, #06D6A0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: rgba(17, 24, 39, 0.9);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .kpi-label {
        color: #94A3B8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .kpi-value {
        color: #FFFFFF;
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0.2rem 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def get_cleaned_data() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load and clean the Titanic dataset once."""
    raw = load_raw_titanic(BASE_DIR / "data" / "titanic.csv")
    return clean_titanic_data(raw)


@st.cache_resource
def get_trained_models(df: pd.DataFrame):
    """Train ML models once and cache the fitted pipelines."""
    return train_and_evaluate_models(df)


def style_fig(fig: go.Figure, title: str | None = None, height: int = 410) -> go.Figure:
    """Apply consistent dark styling across Plotly charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15.5, color="#FFFFFF")) if title else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.75)",
        font=dict(color="#E2E8F0", size=12),
        margin=dict(l=28, r=22, t=52 if title else 24, b=32),
        xaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.14)"),
    )
    return fig


def kpi_card(label: str, value: str, sub: str, accent: str) -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div style="color:{accent}; font-size:0.82rem; font-weight:600;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the interactive Titanic Survival Study dashboard."""
    df, clean_report = get_cleaned_data()
    ml_res = get_trained_models(df)

    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">🚢 Titanic Passenger Survival Study</h1>
            <p class="hero-subtitle">
                Interactive EDA & Machine Learning Survival Predictor · By <b>PRAJIT S T (CIS941)</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## 🎛️ Passenger Filters")
    sex_opts = sorted(df["Sex"].unique().tolist())
    sel_sex = st.sidebar.multiselect("Gender", options=sex_opts, default=sex_opts)
    cls_opts = ["1st Class", "2nd Class", "3rd Class"]
    sel_cls = st.sidebar.multiselect("Passenger Class", options=cls_opts, default=cls_opts)
    port_opts = sorted(df["EmbarkedPort"].unique().tolist())
    sel_port = st.sidebar.multiselect("Embarkation Port", options=port_opts, default=port_opts)
    age_min, age_max = float(df["Age"].min()), float(df["Age"].max())
    age_rng = st.sidebar.slider("Age Range", int(age_min), int(age_max), (int(age_min), int(age_max)))

    fdf = df[
        df["Sex"].isin(sel_sex)
        & df["ClassLabel"].isin(sel_cls)
        & df["EmbarkedPort"].isin(sel_port)
        & df["Age"].between(age_rng[0], age_rng[1])
    ].copy()

    st.sidebar.markdown("---")
    st.sidebar.info(f"Showing **{len(fdf)}** of **{len(df)}** passengers")

    if fdf.empty:
        st.warning("No passengers match your current filters.")
        st.stop()

    best_row = ml_res.metrics_df.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Passengers", f"{len(fdf):,}", f"{int(fdf['Survived'].sum())} survived", "#38BDF8")
    with c2:
        kpi_card("Survival Rate", f"{fdf['Survived'].mean()*100:.1f}%", "Overall cohort share", "#06D6A0")
    with c3:
        kpi_card("Average Age", f"{fdf['Age'].mean():.1f} yrs", f"Median {fdf['Age'].median():.1f} yrs", "#A855F7")
    with c4:
        kpi_card("Average Fare", f"£{fdf['Fare'].mean():.2f}", f"Max £{fdf['Fare'].max():.1f}", "#FBBF24")
    with c5:
        kpi_card("Best ML Model", f"{best_row['Test Accuracy']*100:.1f}%", str(best_row["Model"]), "#EC4899")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Core Survival Drivers",
            "🧬 Age, Fare & Family",
            "🤖 ML Models & Live Predictor",
            "🔎 Cleaned Data Explorer",
        ]
    )

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            gc = (fdf.groupby(["ClassLabel", "Sex"])["Survived"].mean() * 100).reset_index()
            gc["Sex"] = gc["Sex"].str.title()
            fig_gc = px.bar(
                gc,
                x="ClassLabel",
                y="Survived",
                color="Sex",
                barmode="group",
                category_orders={"ClassLabel": cls_opts},
                color_discrete_map={"Female": "#EC4899", "Male": "#38BDF8"},
                text_auto=".1f",
            )
            fig_gc.update_layout(xaxis_title="Class", yaxis_title="Survival Rate (%)", yaxis_range=[0, 110])
            st.plotly_chart(style_fig(fig_gc, "Survival Rate by Class & Gender"), width="stretch")

        with col2:
            surv_pie = fdf["SurvivedLabel"].value_counts().reset_index()
            surv_pie.columns = ["Outcome", "Count"]
            fig_pie = px.pie(
                surv_pie,
                names="Outcome",
                values="Count",
                hole=0.55,
                color="Outcome",
                color_discrete_map={"Survived": "#06D6A0", "Did Not Survive": "#FF5E5B"},
            )
            fig_pie.update_traces(textinfo="percent+label+value")
            st.plotly_chart(style_fig(fig_pie, "Survival Share"), width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            port_df = (fdf.groupby("EmbarkedPort")["Survived"].mean() * 100).reset_index()
            fig_port = px.bar(
                port_df,
                x="EmbarkedPort",
                y="Survived",
                color="EmbarkedPort",
                text_auto=".1f",
                color_discrete_sequence=["#06D6A0", "#38BDF8", "#FF5E5B"],
            )
            fig_port.update_layout(xaxis_title="Embarkation Port", yaxis_title="Survival Rate (%)", showlegend=False)
            st.plotly_chart(style_fig(fig_port, "Survival Rate by Embarkation Port", 380), width="stretch")

        with col4:
            cab_df = fdf.assign(CabinStatus=fdf["HasCabin"].map({0: "No Cabin Listed", 1: "Has Cabin Listed"}))
            cab_agg = (cab_df.groupby("CabinStatus")["Survived"].mean() * 100).reset_index()
            fig_cab = px.bar(
                cab_agg,
                x="CabinStatus",
                y="Survived",
                color="CabinStatus",
                text_auto=".1f",
                color_discrete_sequence=["#FF5E5B", "#FBBF24"],
            )
            fig_cab.update_layout(xaxis_title="", yaxis_title="Survival Rate (%)", showlegend=False)
            st.plotly_chart(style_fig(fig_cab, "Cabin Record vs. Survival Rate", 380), width="stretch")

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig_age = px.histogram(
                fdf,
                x="Age",
                color="SurvivedLabel",
                nbins=24,
                barmode="overlay",
                color_discrete_map={"Survived": "#06D6A0", "Did Not Survive": "#FF5E5B"},
            )
            fig_age.update_layout(xaxis_title="Age (Years)", yaxis_title="Passengers")
            st.plotly_chart(style_fig(fig_age, "Age Distribution by Survival"), width="stretch")

        with col2:
            fig_fare = px.box(
                fdf,
                x="ClassLabel",
                y="Fare",
                color="SurvivedLabel",
                category_orders={"ClassLabel": cls_opts},
                color_discrete_map={"Survived": "#06D6A0", "Did Not Survive": "#FF5E5B"},
            )
            fig_fare.update_layout(xaxis_title="Class", yaxis_title="Fare (£)")
            st.plotly_chart(style_fig(fig_fare, "Ticket Fare Spread by Class & Survival"), width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            fam_df = (fdf.groupby("FamilySize")["Survived"].mean() * 100).reset_index()
            fig_fam = px.bar(
                fam_df,
                x="FamilySize",
                y="Survived",
                color="Survived",
                color_continuous_scale="Tealgrn",
                text_auto=".1f",
            )
            fig_fam.update_layout(xaxis_title="Family Size", yaxis_title="Survival Rate (%)")
            st.plotly_chart(style_fig(fig_fam, "Survival Rate by Family Size", 380), width="stretch")

        with col4:
            title_df = (fdf.groupby("Title")["Survived"].mean() * 100).reset_index()
            fig_title = px.bar(
                title_df.sort_values("Survived"),
                x="Survived",
                y="Title",
                orientation="h",
                color="Survived",
                color_continuous_scale="Plasma",
                text_auto=".1f",
            )
            fig_title.update_layout(xaxis_title="Survival Rate (%)", yaxis_title="")
            st.plotly_chart(style_fig(fig_title, "Survival Rate by Title", 380), width="stretch")

    with tab3:
        st.markdown("### 🏆 Model Benchmark Comparison")
        st.dataframe(ml_res.metrics_df, width="stretch", hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            fig_roc = go.Figure()
            roc_palette = ["#06D6A0", "#FBBF24", "#38BDF8", "#EC4899"]
            for (name, (fpr, tpr, auc)), col in zip(ml_res.roc_curves.items(), roc_palette):
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc:.3f})", line=dict(width=2.5, color=col)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(dash="dash", color="#64748B")))
            fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(style_fig(fig_roc, "ROC Curves on 20% Test Split"), width="stretch")

        with col2:
            top_fi = ml_res.feature_importance_df.head(10).sort_values("Importance")
            fig_fi = px.bar(
                top_fi,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Viridis",
                text_auto=".3f",
            )
            fig_fi.update_layout(xaxis_title="Importance", yaxis_title="")
            st.plotly_chart(style_fig(fig_fi, "Top 10 Survival Predictors"), width="stretch")

        st.markdown("### 🔮 Try the Live Survival Predictor")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            in_sex = st.selectbox("Sex", ["female", "male"])
            in_pclass = st.selectbox("Passenger Class", [1, 2, 3])
        with p2:
            in_age = st.number_input("Age", min_value=0.5, max_value=85.0, value=26.0, step=1.0)
            in_fare = st.number_input("Ticket Fare (£)", min_value=0.0, max_value=520.0, value=32.0, step=2.0)
        with p3:
            in_sibsp = st.number_input("Siblings / Spouses (SibSp)", min_value=0, max_value=8, value=0)
            in_parch = st.number_input("Parents / Children (Parch)", min_value=0, max_value=6, value=0)
        with p4:
            in_embarked = st.selectbox("Embarked", ["S", "C", "Q"])
            in_title = st.selectbox("Title", ["Miss", "Mrs", "Mr", "Master", "Rare"])
            in_cabin = st.checkbox("Has Recorded Cabin?", value=in_pclass == 1)

        fam_sz = int(in_sibsp + in_parch + 1)
        sample = pd.DataFrame(
            [
                {
                    "Age": float(in_age),
                    "Fare": float(in_fare),
                    "SibSp": int(in_sibsp),
                    "Parch": int(in_parch),
                    "FamilySize": fam_sz,
                    "IsAlone": int(fam_sz == 1),
                    "HasCabin": int(in_cabin),
                    "Pclass": int(in_pclass),
                    "Sex": in_sex,
                    "Embarked": in_embarked,
                    "Title": in_title,
                    "Deck": "C" if in_cabin else "Unknown",
                }
            ]
        )
        prob = float(ml_res.best_pipeline.predict_proba(sample)[0, 1])
        pred = int(prob >= 0.5)
        if pred == 1:
            st.success(f"Prediction ({ml_res.best_model_name}): **SURVIVED** — Estimated Probability: **{prob*100:.1f}%**")
        else:
            st.error(f"Prediction ({ml_res.best_model_name}): **DID NOT SURVIVE** — Estimated Survival Probability: **{prob*100:.1f}%**")

    with tab4:
        st.caption(f"Cleaning report: {clean_report}")
        st.dataframe(fdf, width="stretch", hide_index=True, height=360)
        st.download_button(
            "⬇️ Download Filtered Cleaned CSV",
            data=fdf.to_csv(index=False).encode("utf-8"),
            file_name="titanic_cleaned_filtered.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
