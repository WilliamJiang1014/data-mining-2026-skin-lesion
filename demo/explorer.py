"""English companion to the original course dashboard. No training dependencies."""

from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skin_lesion_risk.demo import data_loader as loader

st.set_page_config(page_title="Skin lesion screening · Model explorer", layout="wide")
TEAL, BLUE, GRAY = "#19b59c", "#6796ec", "#899bad"
M5, M4 = "m5_lgke_gnn", "m4_multimodal_fusion"
names = {
    "m0_lightgbm": "LightGBM",
    "m1_cnn_baseline": "EfficientNet-B0",
    "m2_monet_feature_baseline": "MONET features",
    "m3_transformer_baseline": "Swin-Tiny",
    M4: "Multimodal fusion",
    M5: "LGKE-GNN",
}
metrics = {
    "Partial AUC": "pauc_tpr80",
    "AUROC": "auroc",
    "AUPRC": "auprc",
    "Sensitivity": "sensitivity",
    "Specificity": "specificity",
}
notes = {
    "Partial AUC": "Normalized ROC area at sensitivity ≥ 80%.",
    "AUROC": "Area under the ROC curve across all thresholds.",
    "AUPRC": "Area under the precision–recall curve. Positive labels are rare in ISIC.",
    "Sensitivity": "Share of positive cases flagged.",
    "Specificity": "Share of negative cases correctly excluded.",
}


@st.cache_data
def load():
    results = loader.load_main_results(ROOT)
    return (
        results[results.model_name.isin(names)],
        loader.load_all_sample_models(ROOT),
        loader.load_fairness(ROOT),
        loader.load_graph_ablation(ROOT),
        loader.load_pad_zeroshot(ROOT),
        loader.load_pad_finetune(ROOT),
    )


results, samples, groups, ablations, zero, tuned = load()
means = results.groupby("model_name").mean(numeric_only=True)
# Match the four-decimal means printed in the course report.
delta = round(means.loc[M5, "pauc_tpr80"], 4) - round(means.loc[M4, "pauc_tpr80"], 4)


def show(fig, height, key, left=12):
    fig.update_layout(
        height=height,
        margin=dict(l=left, r=24, t=18, b=16),
        font=dict(size=14),
        legend=dict(orientation="h", y=1.15),
    )
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def bars(series, key, highlight="", errors=None, axis_max=1.18, counts=None):
    s = series.dropna()
    if counts is None:
        s = s.sort_values()
    else:
        counts = counts.loc[s.index]
    fig = go.Figure(
        go.Bar(
            x=s.values,
            y=s.index,
            orientation="h",
            width=0.56,
            marker_color=[
                ("#b4bfce" if counts.loc[i, "Positives"] < 10 else BLUE)
                if counts is not None
                else TEAL
                if i == highlight
                else BLUE
                if not highlight
                else GRAY
                for i in s.index
            ],
            text=[f"{v:.4f}" for v in s],
            textposition="outside",
            cliponaxis=False,
            error_x=None
            if errors is None
            else dict(array=errors.reindex(s.index), color="#465973"),
            customdata=None
            if counts is None
            else counts[["Samples", "Positives"]].values,
            hovertemplate="%{y} · %{x:.4f}"
            + (
                ""
                if counts is None
                else "<br>%{customdata[1]:,} positives / %{customdata[0]:,} samples"
            )
            + "<extra></extra>",
        )
    )
    fig.update_xaxes(
        range=[0, axis_max], tickformat=".2g", gridcolor="rgba(125,140,155,.17)"
    )
    fig.update_yaxes(automargin=True)
    if counts is not None:
        fig.update_yaxes(
            type="category",
            autorange="reversed",
            tickmode="array",
            tickvals=s.index,
            ticktext=[
                f"{g} · {n} positive{'s' if n != 1 else ''}"
                for g, n in counts.Positives.items()
            ],
        )
    show(fig, max(200, 48 * len(s) + 50), key)


st.markdown(
    """<style>
.block-container{padding-top:3.5rem;max-width:1280px}
h1{letter-spacing:-.035em;font-size:clamp(1.95rem,4vw,2.65rem)!important}
[data-testid="stMetric"]{border:1px solid #8699af48;border-radius:12px;padding:12px 18px}
[data-testid="stMetricValue"]{font-size:1.75rem}
.eyebrow{font-size:12px;letter-spacing:.13em;font-weight:700;color:#159f8d}
</style><div class="eyebrow">TONGJI UNIVERSITY　 /　 DATA MINING　 /　 2026</div>""",
    unsafe_allow_html=True,
)
st.title("Multimodal skin lesion screening")
st.caption(
    "Explore precomputed model results on ISIC 2024 and PAD-UFES-20. Course research only · No clinical use."
)
st.caption(
    "Interactive explorer by **Zhengyan Jiang** · [Project repository](https://github.com/WilliamJiang1014/data-mining-2026-skin-lesion)"
)
overview, comparison, cases, audit = st.tabs(
    ["Overview", "Model comparison", "Sample explorer", "Robustness & fairness"]
)
with overview:
    st.subheader("Does graph context help rank skin lesions by risk?")
    st.write(
        "We compared six models across five patient-level folds. LGKE-GNN is a graph neural network that connects lesions from the same patient and uses shared attributes and visual similarities."
    )
    for col, (label, val) in zip(
        st.columns(4),
        [
            ("Graph model · partial AUC", f"{means.loc[M5, 'pauc_tpr80']:.4f}"),
            ("Partial AUC vs. fusion", f"{delta * 100:+.2f} pp"),
            ("Graph model · AUROC", f"{means.loc[M5, 'auroc']:.4f}"),
            ("Graph model · AUPRC", f"{means.loc[M5, 'auprc']:.4f}"),
        ],
    ):
        col.metric(
            label,
            val,
            help="Difference in percentage points based on the reported means."
            if "vs." in label
            else None,
        )
    chart, detail = st.columns([2, 1], gap="large")
    with chart:
        st.markdown("#### High-sensitivity performance")
        bars(means.pauc_tpr80.rename(index=names), "overview", names[M5])
        st.caption(
            "ISIC 2024 · Mean normalized partial AUC at sensitivity ≥ 80%. Higher is better."
        )
    with detail:
        st.markdown("#### Reading the results")
        st.write("**The trade-off**")
        st.write(
            f"The graph model achieved the highest partial AUC. Multimodal fusion achieved the highest AUPRC ({means.loc[M4, 'auprc']:.4f} vs. {means.loc[M5, 'auprc']:.4f})."
        )
        st.write("**Why patient-level splits?**")
        st.write(
            "One patient can have many lesions. Keeping each patient in one test fold avoids testing on patients seen during training."
        )
        st.write("**What changes on a new dataset?**")
        st.write(
            "Open Robustness & fairness to compare direct transfer with fine-tuning on PAD."
        )
    with st.expander("How the graph model works"):
        st.image((ROOT / "demo/architecture.svg").read_text(), width="stretch")
    with st.expander("Study design and data splits"):
        st.write(
            "Image and metadata inputs → patient-grouped splits → model training → held-out evaluation. A constant reference is excluded from the six trained models."
        )
        splits = loader.load_split_stats(ROOT)
        st.dataframe(
            splits.rename(
                columns=dict(
                    split="Split",
                    n_samples="Samples",
                    n_positive="Positives",
                    positive_rate="Positive fraction",
                    n_patients="Patients",
                )
            ),
            hide_index=True,
        )
with comparison:
    st.subheader("Compare means and fold variation")
    left, right = st.columns([1, 2])
    metric = left.selectbox("Metric", list(metrics))
    selected = right.multiselect(
        "Models", list(names.values()), default=[names[M5], names[M4], "LightGBM"]
    )
    st.caption(notes[metric] + " Each point represents one held-out patient fold.")
    field = metrics[metric]
    if selected:
        fig = go.Figure()
        rows = []
        for key, name in names.items():
            if name not in selected:
                continue
            x = results[results.model_name == key].sort_values("fold")
            fig.add_scatter(
                x=x.fold,
                y=x[field],
                mode="lines+markers",
                name=name,
                line=dict(
                    color=TEAL
                    if key == M5
                    else BLUE
                    if key == M4
                    else {
                        "m0_lightgbm": "#e59b35",
                        "m1_cnn_baseline": "#cd78b5",
                        "m2_monet_feature_baseline": "#8f81ce",
                        "m3_transformer_baseline": "#a3ae51",
                    }[key]
                ),
                marker_size=9,
            )
            rows.append([name, x[field].mean(), x[field].std(), *x[field].values])
        fig.update_xaxes(dtick=1, tickprefix="Fold ")
        fig.update_yaxes(title=metric, tickformat=".3f")
        show(fig, 345, "folds")
        st.dataframe(
            pd.DataFrame(
                rows,
                columns=["Model", "Mean", "Sample SD"]
                + [f"Fold {i}" for i in range(5)],
            ).round(4),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("Choose at least one model.")
with cases:
    st.subheader("One sample, three models")
    st.caption(
        "100 selected examples from fold 0. This subset overrepresents positive labels. Scores use different scales and are not calibrated probabilities."
    )
    frames = {k: v["predictions"].set_index("sample_id") for k, v in samples.items()}
    first = frames[M5]

    def load_example():
        st.session_state.update(
            reference="All",
            sample="ISIC_0334742",
            rule="High sensitivity",
            disagreements=False,
        )

    left, right = st.columns([1, 2])
    left.button("Load threshold example", on_click=load_example, type="primary")
    disagreements = right.checkbox(
        "Show only model disagreements",
        key="disagreements",
        help="At least one model flags the sample and at least one does not. Each model uses its own threshold.",
    )
    a, b, c = st.columns([1, 1, 1.3])
    subset = a.selectbox(
        "Reference label", ["All", "Positive", "Negative"], key="reference"
    )
    rule = c.selectbox(
        "Threshold rule", ["High sensitivity", "Youden index"], key="rule"
    )
    key = "youden" if rule == "Youden index" else "sensitivity_at_least_0_90"
    decisions = pd.DataFrame(
        {
            model: frame.score >= samples[model]["metrics"]["thresholds"][key]
            for model, frame in frames.items()
        }
    )
    mask = first.label.notna()
    if subset != "All":
        mask &= first.label.eq(int(subset == "Positive"))
    if disagreements:
        mask &= decisions.nunique(axis=1) > 1
    ids = first.index[mask]
    if st.session_state.get("sample") not in ids and len(ids):
        st.session_state.sample = ids[0]
    sid = b.selectbox("Sample ID", list(ids), key="sample", disabled=not len(ids))
    st.caption(
        f"{len(ids)} of {len(first)} examples match the filters. Each model uses its own threshold."
    )
    if sid is None:
        st.info(
            "No examples match. Change the reference label or clear the disagreement filter."
        )
    else:
        st.markdown(
            "**Reference label**　"
            + ("Positive" if first.loc[sid, "label"] else "Negative")
        )
        for col, (model, frame) in zip(st.columns(3), frames.items()):
            score = frame.loc[sid, "score"]
            threshold = samples[model]["metrics"]["thresholds"][key]
            col.metric(names[model], f"{score:.5f}")
            col.write(
                f"Threshold {threshold:.5f} · **{'Flagged' if score >= threshold else 'Below threshold'}**"
            )
        if sid == "ISIC_0334742":
            score = first.loc[sid, "score"]
            other = "Youden index" if rule == "High sensitivity" else "High sensitivity"
            other_key = (
                "youden" if rule == "High sensitivity" else "sensitivity_at_least_0_90"
            )
            other_threshold = samples[M5]["metrics"]["thresholds"][other_key]
            st.info(
                f"Switch to **{other}**. The graph model’s score stays at {score:.5f}, but its threshold changes to {other_threshold:.5f} and the decision flips to **{'Flagged' if score >= other_threshold else 'Below threshold'}**."
            )
    model = st.selectbox(
        "Score distribution",
        list(frames),
        format_func=names.get,
        index=list(frames).index(M5),
    )
    scores = frames[model].score
    hist = go.Figure(go.Histogram(x=scores, nbinsx=40, marker_color=BLUE))
    hist.add_vline(
        x=samples[model]["metrics"]["thresholds"][key],
        line_dash="dot",
        line_color="#e78a32",
    )
    if sid is not None:
        hist.add_vline(x=scores[sid], line_color=TEAL)
    hist.update_xaxes(title="Model score")
    hist.update_yaxes(title="Sample count")
    st.caption(
        f"All {len(scores)} examples · Dotted orange line = threshold"
        + (" · Solid teal line = selected score" if sid is not None else "")
    )
    show(hist, 290, "scores")
with audit:
    view = st.radio(
        "Analysis",
        ["Dataset shift", "Subgroup performance", "Graph ablation"],
        horizontal=True,
    )
    if view == "Dataset shift":
        st.subheader("Can the graph model transfer to PAD-UFES-20?")
        st.write(
            "ISIC uses lesion crops from 3D total-body photographs. PAD uses smartphone photos taken in a different clinical setting. Direct transfer uses the ISIC model without PAD training. Fine-tuning uses PAD training folds before evaluation on held-out PAD patients."
        )
        fig = go.Figure()
        for label, table, color in [
            ("Direct transfer", zero, BLUE),
            ("Fine-tuned on PAD", tuned, TEAL),
        ]:
            x = table.set_index("metric").loc[list(metrics.values())]
            fig.add_bar(
                name=label,
                x=list(metrics),
                y=x["mean"],
                marker_color=color,
                text=x["mean"].map("{:.4f}".format),
                textposition="outside",
            )
        fig.update_yaxes(range=[0, 1.06])
        show(fig, 365, "pad")
        st.caption(
            "The fine-tuned results measure adaptation to PAD, not zero-shot generalization."
        )
    elif view == "Subgroup performance":
        mapping = {
            "Sex": "性别",
            "Age": "年龄段",
            "Anatomical site": "解剖部位",
            "Fitzpatrick type": "Fitzpatrick 类型（PAD）",
        }
        a, b = st.columns(2)
        group = a.selectbox("Group by", list(mapping))
        field = b.selectbox("Measure", ["AUROC", "Sensitivity", "False negative rate"])
        df = groups[groups.group_variable == mapping[group]].copy()
        st.subheader(
            ("PAD-UFES-20" if group == "Fitzpatrick type" else "ISIC 2024")
            + " · "
            + group
        )
        df["subgroup"] = df.subgroup.replace(
            {"UNK": "Unknown", ">=80": "≥80", "40-59": "40–59", "60-79": "60–79"}
        )
        if group == "Fitzpatrick type":
            df["subgroup"] = df.subgroup.str.replace(
                r"^([1-6])\.0$", r"Type \1", regex=True
            )
        df = df.sort_values(
            "subgroup", key=lambda col: col.eq("Unknown"), kind="stable"
        )
        df = df.rename(
            columns={
                "subgroup": "Group",
                "n_samples": "Samples",
                "n_positive": "Positives",
                "auroc": "AUROC",
                "sensitivity": "Sensitivity",
                "fnr": "False negative rate",
            }
        ).set_index("Group")
        st.caption(
            "Gray bars mark groups with fewer than 10 positives. These estimates can be unstable. Undefined values appear only in the table."
        )
        bars(df[field], "groups", counts=df)
        st.dataframe(
            df[["Samples", "Positives", "AUROC", "Sensitivity", "False negative rate"]],
            width="stretch",
        )
    else:
        st.subheader("Graph variants")
        st.write(
            "The full model also uses the final training configuration, so differences reflect both architecture and training. Prototype attention alone was evaluated on two folds. All other rows use five."
        )
        metric = st.selectbox(
            "Ablation metric", ["Partial AUC", "AUPRC", "False negative rate"]
        )
        key = {**metrics, "False negative rate": "fnr"}[metric]
        ab = ablations.set_index("variant").rename(
            index={
                "lesion_only": "No graph (image + metadata)",
                "attributes": "Attribute nodes",
                "patient": "Same-patient edges",
                "visual_knn": "Visual kNN edges",
                "prototypes": "Prototype attention",
            }
        )
        full = results[results.model_name == M5].copy()
        full["fnr"] = 1 - full["sensitivity"]
        ab.loc["Full LGKE-GNN", "n_folds"] = len(full)
        for field in ["pauc_tpr80", "auprc", "fnr"]:
            ab.loc["Full LGKE-GNN", field] = (
                f"{full[field].mean():.4f} ± {full[field].std():.4f}"
            )
        st.caption(
            ("Lower is better." if key == "fnr" else "Higher is better.")
            + " Bars show means. The table reports mean ± sample SD. The no-graph variant is a separate experiment from the multimodal fusion baseline."
        )
        ab.index = [
            f"{name} ({int(count)} folds)" for name, count in zip(ab.index, ab.n_folds)
        ]
        values = ab[key].map(loader.parse_plus_minus)
        bars(
            values.str[0],
            "ablation",
            highlight=f"Full LGKE-GNN ({len(full)} folds)",
            axis_max={"auprc": 0.12 * 1.18, "fnr": 0.15}.get(key, 1.18),
        )
        st.dataframe(
            ab[["pauc_tpr80", "auprc", "fnr"]].rename(
                columns={
                    "pauc_tpr80": "Partial AUC",
                    "auprc": "AUPRC",
                    "fnr": "False negative rate",
                }
            ),
            width="stretch",
        )
