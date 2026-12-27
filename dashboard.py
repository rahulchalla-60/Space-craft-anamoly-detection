import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
from typing import cast

from src.phase2.reconstruction import ROOT, CONFIG, OUT as DATA
from src.phase5.compare import NASA, START, TAIL, OUT as RESULTS
from src.phase6.inference import MODELS, intervals, predict

st.set_page_config(page_title="Orbit | Telemetry review", layout="wide")
torch.set_num_threads(CONFIG["threads"])


@st.cache_data(max_entries=12)
def analyze(channel):
    raw = np.load(ROOT / "data/test" / f"{channel}.npy")
    runs = {key: predict(channel, raw, key) for key in MODELS}
    with np.load(DATA / f"{channel}.npz") as archive:
        labels = archive["labels"] if "labels" in archive else None
    forecast = np.load(NASA / "y_hat" / f"{channel}.npy")
    residual = np.abs(raw[START:-TAIL, 0] - forecast)
    proxy = np.zeros(len(raw), bool)
    proxy[START:-TAIL] = residual > np.quantile(residual, .99)
    return runs, labels, proxy


manifest = pd.read_csv(DATA / "manifest.csv")
guides = {
    "global": "One autoencoder learns patterns in F0 across all 82 channels.",
    "individual": "Each of the 82 channels has its own autoencoder trained only on that channel’s F0.",
    "multivariate": "Two autoencoders use F0 and command indicators, one per feature layout. Only F0 reconstruction error triggers alerts.",
    "baseline": "Rolling Z compares F0 with the previous 250 samples. It needs no neural network and produces no reconstruction.",
}
definitions = {
    "precision": "Of the samples flagged, what share were labelled anomalous?",
    "recall": "Of the labelled anomalous samples, what share were flagged?",
    "f1": "Harmonic mean of precision and recall. A high score requires both.",
    "fp": "Normal samples flagged by mistake. Consecutive samples count separately.",
}


def comparison_table(frame):
    display = frame.rename(index=names).copy()
    for key in ("precision", "recall", "f1", "fpr", "mean_ap"):
        if key in display:
            display[key] = display[key].map("{:.2%}".format)
    display.index.name = "Detector"
    st.dataframe(display.rename(columns={"precision":"Precision", "recall":"Recall", "f1":"F1",
        "fpr":"False alarm rate", "mean_ap":"Mean AP", "hits":"Events hit", "events":"Events",
        "tp":"TP", "fp":"FP", "tn":"TN", "fn":"FN"}), width="stretch")


st.caption("ORBIT    /    SPACECRAFT TELEMETRY     •     OFFLINE REVIEW")
st.title("Anomaly explorer")
st.write("Choose a telemetry stream, then see where a detector’s alerts agree with NASA’s labels.")
left, middle, right = st.columns([1, 1, 2])
craft = left.selectbox("Spacecraft", ["SMAP", "MSL"], help="SMAP is the Soil Moisture Active Passive satellite. MSL is the Mars Science Laboratory mission (Curiosity rover).")
channels = manifest.loc[manifest.features == (25 if craft == "SMAP" else 55), "channel"].tolist()
channel = middle.selectbox("Channel", channels, index=channels.index("P-2" if craft == "SMAP" else "M-1"),
                           help="One anonymized telemetry stream. The sensor name and physical units are not supplied.")
mode = right.selectbox("Detector", list(MODELS), format_func=lambda key: MODELS[key],
                       help="AE means autoencoder. The selection changes the metric cards, charts and alert list.")
mission = "Soil Moisture Active Passive satellite" if craft == "SMAP" else "Mars Science Laboratory · Curiosity rover"
features = 25 if craft == "SMAP" else 55
st.caption(f"{mission} · {len(channels)} channels · {features} features per sample")
st.markdown(f"**{MODELS[mode]}** · {guides[mode]}")
with st.expander("What are channels, features and autoencoders?"):
    st.write(f"{channel} is one anonymized sequence. Each sample contains one measurement (F0) and command indicators F1–F{features-1}. We don’t know the physical sensor or its units.")
    st.write("An autoencoder (AE) compresses a window of 32 samples and tries to reproduce it. A poor reconstruction can indicate unusual behaviour, not necessarily a spacecraft fault. Overlapping windows can include later samples, so this is offline analysis.")
    for key, explanation in guides.items():
        st.markdown(f"**{MODELS[key]}:** {explanation}")
    st.write("NASA supplied forecasts, not interactive detector alerts. We use their errors as a comparison only. T-10 is grouped with MSL by its 55-feature layout.")
runs, labels, proxy = analyze(channel)
table = runs[mode].copy()
if labels is not None:
    table["label"] = labels
else:
    st.info("T-10 has no reference labels. Metrics and reference intervals are unavailable.")
names = {**MODELS, "NASA_top1pct": "NASA error · top 1%"}
metrics = pd.read_csv(RESULTS / "channels.csv")
metrics = metrics[metrics.channel == channel].set_index("model")
if labels is not None:
    row = cast(pd.Series, metrics.loc[mode])
    tp, fp, tn, fn = (int(row[k]) for k in ("tp","fp","tn","fn"))
    st.subheader(f"How well did {MODELS[mode]} detect anomalies on {channel}?")
    for col, (key, title) in zip(st.columns(4), [("precision", "Precision"), ("recall", "Recall"),
                                                 ("f1", "F1 score"), ("fp", "False positives")]):
        col.metric(title, f"{row[key]:.2%}" if key != "fp" else f"{row[key]:,.0f}", border=True, help=definitions[key])
    st.write(f"The detector caught **{tp:,} of {tp+fn:,}** labelled anomalous samples, missed **{fn:,}** and flagged **{fp:,}** normal samples.")
    st.caption(f"Cards use samples {START:,}–{len(table)-TAIL-1:,}. We exclude the first {START} and last {TAIL} to match NASA’s forecast coverage. The charts and download show the full test series.")
    with st.expander("Understand the metrics and confusion matrix"):
        for key, title in zip(definitions, ["Precision", "Recall", "F1 score", "False positives"]):
            st.markdown(f"**{title}** · {definitions[key]}")
        st.table(pd.DataFrame({"Predicted normal":[tn,fn], "Predicted anomaly":[fp,tp]},
                              index=["Actual normal","Actual anomaly"]))
        st.caption("Rows are reference labels. The diagonal counts correct decisions. If there are no positive predictions, precision and F1 are reported as zero.")
        if channel == "P-2":
            st.write("P-2 has two overlapping NASA annotations. We use their union, samples 5,300–6,575 inclusive, as one event.")
if table.alert.all():
    st.warning("Every sample is flagged. This detector cannot distinguish normal activity on this channel.")
if not table.alert.any():
    st.info("No alerts at this channel’s validation cutoff.")

st.subheader("Read the timeline")
st.caption("Each position is a sample number, not elapsed seconds. Drag to zoom across all three panels. Double-click to reset.")
with st.expander("How do I read these charts?", expanded=True):
    st.markdown("**1 · Telemetry.** Blue is the original measurement. Coral dots are alerts. " +
                ("Green is the model’s reconstruction. " if mode != "baseline" else "Rolling Z has no green reconstruction line. ") +
                ("Gold shading marks labelled events. Dots inside are hits; dots outside are false alarms. Gold without dots is a missed event." if labels is not None else "Without labels, we can’t tell whether these alerts are correct."))
    rule = ("The score is the absolute distance from the previous 250 samples’ mean in standard deviations. A flat history uses one normalized unit."
            if mode == "baseline" else "We square each window’s reconstruction error on standardized F0, then average those errors at each sample. The score is not simply the gap between the two displayed lines.")
    st.markdown(f"**2 · Score.** {rule} An alert fires only when purple rises **above** the dashed cutoff ({table.threshold.iloc[0]:.5g}). The cutoff is the 99th percentile of this detector’s validation scores on {channel}, not a probability.")
    st.markdown("**3 · Detector strips.** Coral means flagged, dark means not flagged and blank means unavailable. " +
                ("Compare each row with the reference strip, where coral marks labelled anomalies." if labels is not None else "No reference strip is available for this channel."))
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.085,
                    subplot_titles=("1   /   Observed telemetry", "2   /   Score vs. cutoff", "3   /   Detector agreement"),
                    row_heights=[.46, .29, .25])
for field, title, color, axis in [("F0", "Telemetry", "#65c4ff", 1),
                                  ("reconstruction", "Reconstruction", "#64e6bc", 1),
                                  ("score", "Anomaly score", "#b5a1ff", 2),
                                  ("threshold", "Cutoff", "#ffc568", 2)]:
    if field in table:
        fig.add_trace(go.Scatter(x=table["sample"], y=table[field], name=title,
                                 line=dict(color=color, width=1.5, dash="dash" if field=="threshold" else "solid")),
                      row=axis, col=1)
if labels is not None:
    for a, b in intervals(labels):
        fig.add_vrect(x0=a-.5, x1=b+.5, fillcolor="#ffc568", opacity=.15, line_width=0, row=1, col=1)
alerts = table[table.alert]
fig.add_trace(go.Scatter(x=alerts["sample"], y=alerts.F0, mode="markers", name="Alert",
                         marker=dict(size=4, color="#ff8075")), row=1, col=1)
bands = {names[k]: v.alert.to_numpy() for k, v in runs.items()}
bands[names["NASA_top1pct"]] = proxy
if labels is not None:
    bands["Reference"] = labels
matrix = np.array(list(bands.values()), dtype=float)
matrix[3, ~runs["baseline"].valid.to_numpy()] = np.nan
matrix[4, :START] = matrix[4, -TAIL:] = np.nan
fig.add_trace(go.Heatmap(z=matrix, y=list(bands), ygap=3, showscale=False, zmin=0, zmax=1,
                         text=np.where(matrix == 1, "Anomaly", "Normal"), hoverongaps=False,
                         colorscale=[[0, "#22334a"], [1, "#ff887b"]],
                         hovertemplate="%{y} · sample %{x} · %{text}<extra></extra>"), row=3, col=1)
fig.update_layout(height=720, margin=dict(t=90, l=0, r=10, b=0), hovermode="x unified",
                  legend=dict(orientation="h", y=1.12), plot_bgcolor="#101d2e")
fig.update_xaxes(title_text="Test sample", row=3, col=1)
fig.update_yaxes(title_text="F0", row=1, col=1)
fig.update_yaxes(title_text="Score", row=2, col=1)
st.plotly_chart(fig, width="stretch", theme=None)
st.caption("NASA error · top 1% highlights unusually large errors in saved forecasts. These are not NASA’s original detector alerts.")
detail, events_tab, comparison = st.tabs(["Alert intervals", "Labelled events", "Model comparison"])
with detail:
    st.caption("Consecutive alerts form one interval. Start and end are included: samples 10 through 14 count as five. Zooming does not change this full-series list.")
    ranges = intervals(table.alert)
    st.write(f"{len(ranges):,} intervals · {len(alerts):,} flagged samples · cutoff {table.threshold.iloc[0]:.5g}")
    st.dataframe(pd.DataFrame([(a,b,b-a+1) for a,b in ranges], columns=["Start","End","Samples"]),
                 hide_index=True, height=210)
    st.download_button("Download sample scores", table.to_csv(index=False), f"{channel}_{mode}.csv","text/csv")
    st.caption("The CSV contains one row per sample. Valid means the detector had enough data to score it. Alert is the detector’s decision; label is the reference, when available.")
with events_tab:
    if labels is None:
        st.info("No labelled events are available for T-10. This does not mean the channel is anomaly-free.")
    else:
        events = pd.read_csv(RESULTS / "events.csv")
        selected = events[(events.channel == channel) & (events.model == mode)].copy()
        st.subheader(f"{int(selected.hit.sum())} of {len(selected)} events detected")
        st.write("One alert inside an event counts as a hit. Coverage shows how much of the event was flagged. Delay counts samples from the start to the first hit, not seconds or live response time.")
        selected["Coverage"] = (selected.covered / selected.length).map("{:.1%}".format)
        selected["First hit delay"] = selected.delay.map(lambda n: "Missed" if pd.isna(n) else f"{int(n)} samples")
        st.dataframe(selected[["kind","first","last","Coverage","First hit delay"]].rename(
            columns={"kind":"Type","first":"Start","last":"End"}), hide_index=True)
        st.caption("Point means an unusual value; contextual means unusual for its surroundings. Boundaries are original labels, but coverage uses only the matched evaluation range.")
with comparison:
    st.write("Higher precision, recall and F1 are better. Lower false alarm rate is better: it is the share of normal samples incorrectly flagged.")
    st.caption("TP = correct alerts · TN = correctly unflagged · FP = false alarms · FN = missed anomalies. These counts refer to samples, not events.")
    if labels is not None:
        st.markdown(f"**1 · Which detector worked best on {channel}?**")
        st.caption("Compare F1 for balanced detection. The NASA row uses a different cutoff; see the common ranking test below.")
        comparison_table(metrics[["precision","recall","f1","fpr","fp","fn"]])
    st.markdown("**Overall · 81 labelled channels**")
    st.caption("These four detectors use validation cutoffs. F1 pools all evaluated samples. An event needs just one alert to count as detected.")
    summary = pd.read_csv(RESULTS / "summary.csv").set_index("model")
    comparison_table(summary.loc[list(MODELS), ["precision","recall","f1","fpr","hits","events"]])
    st.markdown("**Common ranking test · including NASA forecast errors**")
    st.write("For this table only, every method flags scores above its own 99th percentile on each channel’s matched test data. Ties can reduce the alert count. This offline rule is different from the validation cutoff above.")
    st.caption("Mean AP averages each channel’s average precision across score thresholds. Higher values mean anomalous samples tend to rank nearer the top. Events hit are out of 104.")
    comparison_table(pd.read_csv(RESULTS / "ranking.csv").set_index("model").rename(index={"NASA":"NASA forecast error"}))
