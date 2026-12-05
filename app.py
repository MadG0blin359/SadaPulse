"""SadaPulse - upload a podcast CSV, get per-clip emotions, a 5-minute trend and a timeline.

Plan section 11.2.  Upload contract (execution plan step 6):

* required: a `start_s` column **and** at least one text column -
  `human_transcript` (preferred) or `transcript`;
* everything else is optional.  `segment_id`, `end_s` and `duration_s` improve the
  timeline and the ordering, and `episode` is used to label the charts.

The encoder is the one the head was trained on, read from `weights/config.json`;
the text prefix, pooling and L2 normalisation all come from there too.  Getting
any of them wrong is a silent accuracy loss, which is why nothing is hard-coded
here.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

from model_def import load_head, load_labels

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
BIN_SECONDS = 300
TEXT_COLUMNS = ("human_transcript", "transcript")

# One fixed colour per emotion, used by both charts so a class keeps its colour
# across panels.  The hues are chosen to stay apart for the classes that actually
# co-occur on one episode; the first cut reused Plotly's default blues for
# `neutral` and `hopeful`, which stacked as two near-identical bands.
EMOTION_COLORS = {
    "neutral": "#8A8F98",
    "happy": "#E6A700",
    "hopeful": "#1B9E77",
    "excited": "#E4572E",
    "surprise": "#D6336C",
    "sarcastic": "#FF7A00",
    "anger": "#D7263D",
    "contempt": "#7A4FBF",
    "sad": "#1F6FEB",
    "fear": "#0E9AA7",
    "disgust": "#6B8E23",
    "sympathetic": "#8C564B",
}

st.set_page_config(page_title="SadaPulse", page_icon="🎧", layout="wide")


# --------------------------------------------------------------------------- #
# Cached resources - loaded once per session, never per batch
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="Loading the text encoder (first run downloads ~1 GB)…")
def load_encoder(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


@st.cache_resource(show_spinner="Loading the emotion classifier…")
def load_classifier(weights_dir: str):
    directory = Path(weights_dir)
    head, config = load_head(directory)
    labels = load_labels(directory)
    return head, config, labels


def embed(texts: list[str], config: dict, progress=None) -> np.ndarray:
    """Pool in fp32 on CPU and L2-normalise, exactly as in training.

    The pooling is read from `config["pooling"]`.  This matters for more than
    tidiness: the exported head was trained on `[CLS]` vectors, so pooling with
    the masked mean here would feed it a different space and quietly cost most
    of the accuracy - the failure mode the config file exists to prevent.
    """
    tokenizer, encoder = load_encoder(config["encoder"])
    prefix = config.get("prefix", "")
    pooling = str(config.get("pooling", "mean")).lower()
    if pooling not in ("cls", "mean"):
        raise ValueError(f"unknown pooling {pooling!r} in weights/config.json")
    batch_size = 16
    out: list[np.ndarray] = []
    total = max(1, (len(texts) + batch_size - 1) // batch_size)

    with torch.no_grad():
        for index, start in enumerate(range(0, len(texts), batch_size)):
            batch = [prefix + text for text in texts[start:start + batch_size]]
            encoded = tokenizer(batch, padding=True, truncation=True,
                                max_length=int(config.get("max_length", 256)),
                                return_tensors="pt")
            hidden = encoder(**encoded).last_hidden_state.float()
            if pooling == "cls":
                pooled = hidden[:, 0, :]
            else:
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            out.append(pooled.numpy())
            if progress is not None:
                progress.progress(min(1.0, (index + 1) / total),
                                  text=f"Embedding batch {index + 1} of {total}")

    vectors = np.concatenate(out, axis=0).astype(np.float32)
    if config.get("normalise", True):
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors


def predict(texts: list[str], head, config: dict, progress=None) -> tuple[np.ndarray, np.ndarray]:
    vectors = embed(texts, config, progress)
    with torch.no_grad():
        logits = head(torch.from_numpy(vectors)).numpy()
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    return probabilities.argmax(axis=1), probabilities.max(axis=1)


# --------------------------------------------------------------------------- #
# Upload validation
# --------------------------------------------------------------------------- #

def read_upload(uploaded) -> tuple[pd.DataFrame | None, str | None]:
    """Return `(frame, error)`; `error` names every missing column at once."""
    try:
        frame = pd.read_csv(uploaded, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 - the user gets the message, not a traceback
        return None, f"Could not read the CSV: {exc}"

    frame.columns = [str(column).strip() for column in frame.columns]
    missing = []
    if "start_s" not in frame.columns:
        missing.append("start_s")
    if not any(column in frame.columns for column in TEXT_COLUMNS):
        missing.append("human_transcript (or transcript)")
    if missing:
        return None, ("Missing required column(s): " + ", ".join(missing) +
                      ". The file needs `start_s` and a text column.")
    if frame.empty:
        return None, "The CSV has a header but no rows."
    return frame, None


def text_column(frame: pd.DataFrame) -> str:
    """Prefer the corrected transcript, fall back to the raw one."""
    for column in TEXT_COLUMNS:
        if column in frame.columns and frame[column].str.strip().ne("").any():
            return column
    return TEXT_COLUMNS[0]


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #

def trend_chart(frame: pd.DataFrame, labels: list[str]):
    """Mean emotion share per 5-minute bin, as a stacked area chart."""
    bins = frame["time_bin"].unique()
    rows = []
    for bin_index in sorted(bins):
        part = frame[frame["time_bin"] == bin_index]
        counts = part["predicted"].value_counts()
        total = counts.sum()
        for label in labels:
            if label in counts.index:
                rows.append({"minutes": int(bin_index) * BIN_SECONDS // 60,
                             "emotion": label, "share": float(counts[label] / total)})
    chart_data = pd.DataFrame(rows)
    if chart_data.empty:
        return None
    return px.area(chart_data, x="minutes", y="share", color="emotion",
                   color_discrete_map=EMOTION_COLORS,
                   title="Emotion share per 5-minute bin", groupnorm="fraction")


def timeline_chart(frame: pd.DataFrame, labels: list[str]):
    """One lane per predicted emotion, marked where that emotion occurs in time.

    The first version put every clip on its own y row.  That is faithful but
    unreadable: 200 rows in one 500-px chart are about 2 px tall, so the marks
    traced the diagonal that clip order has to trace and no colour could be told
    apart.  Lanes keep the episode time axis and make the colour redundant with
    the row label, so the panel still reads in grey-scale.
    """
    plot = frame.copy()
    if "end_s" in plot.columns:
        plot["end"] = pd.to_numeric(plot["end_s"], errors="coerce")
    else:
        plot["end"] = np.nan
    start = pd.to_numeric(plot["start_s"], errors="coerce")
    plot["start"] = start
    fallback = pd.to_numeric(plot.get("duration_s", pd.Series(index=plot.index, dtype=float)),
                             errors="coerce")
    plot["end"] = plot["end"].fillna(start + fallback.fillna(5.0)).fillna(start + 5.0)
    plot["clip"] = np.arange(len(plot)) + 1

    # px.timeline only understands datetimes. Handed bare seconds it reads them as
    # epoch milliseconds, so every bar collapses into ~0 s around 1970-01-01 and the
    # chart draws axes with no marks (what the first deploy showed). Offset them onto
    # the epoch instead, then label the axis as elapsed episode time.
    plot["start_dt"] = pd.to_datetime(plot["start"], unit="s", errors="coerce")
    plot["end_dt"] = pd.to_datetime(plot["end"], unit="s", errors="coerce")
    plot["clock"] = plot["start_dt"].dt.strftime("%H:%M:%S")

    counts = frame["predicted"].value_counts()
    lanes = [label for label in counts.index if label in labels]  # most frequent first
    hover = ["clip", "clock"] + (["confidence"] if "confidence" in plot.columns else [])

    figure = px.timeline(plot, x_start="start_dt", x_end="end_dt", y="predicted",
                         color="predicted", color_discrete_map=EMOTION_COLORS,
                         hover_data=hover, title="Per-clip emotion timeline")
    figure.update_xaxes(title="episode time", tickformat="%H:%M:%S", automargin=True)
    # categoryarray runs bottom-to-top, so reverse the frequency order to put the
    # dominant emotion on the top lane.
    figure.update_yaxes(title="", categoryorder="array", automargin=True,
                        categoryarray=list(reversed(lanes)))
    figure.update_layout(legend_title_text="predicted",
                         margin=dict(l=10, r=10, t=60, b=40))
    return figure


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

def main() -> None:
    st.title("SadaPulse")
    st.caption("Urdu podcast emotion from the transcript, clip by clip.")

    if not (WEIGHTS / "config.json").exists():
        st.error("`weights/config.json` is missing. Run `src/export_artifacts.py` on Kaggle "
                 "and commit its output into `streamlit_app/weights/`.")
        st.stop()

    head, config, labels = load_classifier(str(WEIGHTS))

    with st.sidebar:
        st.subheader("Model")
        st.write(f"**Encoder** {config['encoder']}")
        st.write(f"**Text** `{config.get('text_column', 'human_transcript')}`")
        st.write(f"**Classes** {len(labels)}")
        metrics = config.get("metrics") or {}
        if "macro_f1" in metrics:
            st.metric("Test macro-F1", f"{float(metrics['macro_f1']):.3f}")
        if "uar" in metrics:
            st.metric("Test UAR", f"{float(metrics['uar']):.3f}")
        with st.expander("Class labels"):
            st.write(", ".join(labels))

    uploaded = st.file_uploader("Upload an episode CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV with `start_s` and either `human_transcript` or `transcript`. "
                "Nothing is stored: the file is analysed in memory for this session only.")
        return

    frame, error = read_upload(uploaded)
    if error:
        st.error(error)
        return

    column = text_column(frame)
    st.success(f"{len(frame):,} clips · reading `{column}`")

    if st.button("Analyse episode", type="primary"):
        progress = st.progress(0.0, text="Starting…")
        with st.spinner("Running inference on CPU…"):
            predicted, confidence = predict(frame[column].astype(str).tolist(), head, config, progress)
        progress.empty()

        result = frame.copy()
        result["predicted"] = [labels[index] for index in predicted]
        result["confidence"] = np.round(confidence, 4)
        result["time_bin"] = (pd.to_numeric(result["start_s"], errors="coerce")
                              .fillna(0).floordiv(BIN_SECONDS).astype(int))

        st.subheader("Predictions")
        show = [c for c in ("segment_id", "start_s", "predicted", "confidence", column)
                if c in result.columns]
        st.dataframe(result[show], width="stretch", height=320)
        st.download_button("Download predictions as CSV",
                           result.to_csv(index=False).encode("utf-8"),
                           file_name="sadapulse_predictions.csv", mime="text/csv")

        st.subheader("Trend and timeline")
        trend = trend_chart(result, labels)
        if trend is not None:
            st.plotly_chart(trend, width="stretch")
        st.plotly_chart(timeline_chart(result, labels), width="stretch")

        st.caption(f"Distribution: {json.dumps(result['predicted'].value_counts().to_dict())}")


if __name__ == "__main__":
    main()
