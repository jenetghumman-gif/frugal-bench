"""Green Model Picker: find the cheapest model that is accurate enough for your data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frugal_bench import Point, frontier, make_sample, monthly_co2_kg, pick, run_benchmark  # noqa: E402

st.set_page_config(page_title="Green Model Picker", page_icon="🌱")
st.title("Green Model Picker")
st.write(
    "Upload labeled text and set an accuracy target. The app tests several models on "
    "your data and recommends the one that uses the least energy while still hitting it."
)

source = st.radio("Data", ["Built-in sample (synthetic reviews)", "Upload a CSV"])
if source.startswith("Built-in"):
    texts, labels = make_sample(1500)
else:
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        st.stop()
    df = pd.read_csv(upload).dropna()
    text_col = st.selectbox("Text column", df.columns)
    label_col = st.selectbox("Label column", df.columns, index=min(1, len(df.columns) - 1))
    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].astype(str).tolist()

col1, col2 = st.columns(2)
target = col1.slider("Minimum accuracy (%)", 50, 99, 85) / 100
volume = col2.number_input("Predictions per month", min_value=1000, value=1_000_000, step=100_000)
repeats = st.slider("Runs per model (more runs show the spread)", 1, 5, 3)
use_cc = st.checkbox("Use CodeCarbon if installed (slower)")

if st.button("Run benchmark", type="primary"):
    with st.spinner("Training and testing models..."):
        try:
            st.session_state["results"] = run_benchmark(
                texts, labels, repeats=repeats, use_codecarbon=use_cc
            )
        except ValueError as err:
            st.error(str(err))
            st.stop()

results = st.session_state.get("results")
if results:
    points = [Point(r.name, r.accuracy, max(r.co2_g, 1e-9)) for r in results]
    best_names = frontier(points)
    choice = pick(points, target)

    if choice is None:
        st.warning("No model reached that accuracy. Try a lower target or more data.")
    else:
        chosen = next(r for r in results if r.name == choice.name)
        st.success(
            f"Recommended: {chosen.name}. It reached {chosen.accuracy:.1%} accuracy and "
            f"would emit about {monthly_co2_kg(chosen, volume):.4f} kg CO2 a month "
            f"for {volume:,} predictions (estimate)."
        )

    table = pd.DataFrame(
        {
            "Model": [r.name for r in results],
            "Accuracy": [r.accuracy for r in results],
            "CO2 g (median)": [r.co2_g for r in results],
            "CO2 g (min to max)": [f"{r.co2_g_min:.2e} to {r.co2_g_max:.2e}" for r in results],
            "Train s": [r.train_s for r in results],
            "On frontier": [r.name in best_names for r in results],
        }
    )
    st.dataframe(table, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "model": [r.name for r in results],
            "accuracy": [r.accuracy for r in results],
            "co2_g": [max(r.co2_g, 1e-9) for r in results],
            "on_frontier": [r.name in best_names for r in results],
        }
    )
    base = alt.Chart(chart_df).encode(
        x=alt.X("co2_g:Q", scale=alt.Scale(type="log"), title="CO2 in grams (log scale)"),
        y=alt.Y("accuracy:Q", scale=alt.Scale(zero=False), title="Accuracy"),
    )
    points_layer = base.mark_circle(size=140).encode(
        color=alt.Color("on_frontier:N", title="On frontier"),
        tooltip=["model", "accuracy", "co2_g"],
    )
    labels_layer = base.mark_text(align="left", dx=10).encode(text="model:N")
    st.altair_chart(points_layer + labels_layer, use_container_width=True)

    st.caption(
        f"Hardware: {results[0].hardware}. Energy method: {results[0].method}. "
        "All models ran on this machine in this session. Figures are estimates "
        "(runtime times an assumed power draw, or CodeCarbon when switched on), "
        "so use them to compare models, not as exact measurements."
    )
