import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import re
import html as html_module
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
FULL_DATA_PATH = BASE_DIR / "outputs" / "giftcards_preprocessed_full.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
SAMPLE_SIZE = 1000


#Loading preprocessed data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["review_text_clean", "sentiment_label"])
    df = df[df["review_text_clean"].str.strip() != ""]
    return df.reset_index(drop=True)


#Take random samples of 1000 reviews
def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:

    frames = []
    for label, group in df.groupby("sentiment_label"):
        k = max(1, int(round(n * len(group) / len(df))))
        frames.append(group.sample(n=k, random_state=seed))
    sample = pd.concat(frames)

    if len(sample) > n:
        sample = sample.sample(n=n, random_state=seed)
    elif len(sample) < n:
        remaining = df.drop(sample.index)
        extra = remaining.sample(n=n - len(sample), random_state=seed)
        sample = pd.concat([sample, extra])
    return sample.reset_index(drop=True)


#Writing additional function-helpers to prepare text for VADER and TextBlob
def preprocess_for_vader(text: str) -> str:
    """Minimal cleaning — keep caps, punctuation, emoticons for VADER."""
    if not isinstance(text, str):
        return ""
    text = html_module.unescape(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_for_textblob(text: str) -> str:
    """Heavier cleaning — lowered, no URLs, normalised whitespace."""
    if not isinstance(text, str):
        return ""
    text = html_module.unescape(text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.lower()
    return text


#Initializing Vader model

def vader_label(compound: float) -> str:
    """Map VADER compound score to three-class label."""
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    return "neutral"


def run_vader(df: pd.DataFrame) -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer()

    if "text" in df.columns:
        vader_input = df["text"].apply(preprocess_for_vader)
    else:
        vader_input = df["review_text_clean"].apply(preprocess_for_vader)

    scores = vader_input.apply(lambda t: analyzer.polarity_scores(t))
    df["vader_neg"] = scores.apply(lambda s: s["neg"])
    df["vader_neu"] = scores.apply(lambda s: s["neu"])
    df["vader_pos"] = scores.apply(lambda s: s["pos"])
    df["vader_compound"] = scores.apply(lambda s: s["compound"])
    df["vader_pred"] = df["vader_compound"].apply(vader_label)
    return df


#initializing textBlob model
def textblob_label(compound: float) -> str:
    """Map TextBlob compound to three-class label."""
    if compound > 0.1:
        return "positive"
    elif compound < -0.1:
        return "negative"
    return "neutral"


def run_textblob(df: pd.DataFrame) -> pd.DataFrame:
    tb_input = df["review_text_clean"].apply(preprocess_for_textblob)
    compounds = tb_input.apply(lambda t: TextBlob(t).sentiment.polarity)
    subjectivities = tb_input.apply(lambda t: TextBlob(t).sentiment.subjectivity)

    df["tb_compound"] = compounds
    df["tb_subjectivity"] = subjectivities
    df["tb_pred"] = df["tb_compound"].apply(textblob_label)
    return df


LABELS = ["negative", "neutral", "positive"]


def evaluate_model(y_true, y_pred, model_name: str) -> dict:
    """Return a dict of metrics for one model."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    return {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision (weighted)": round(prec, 4),
        "Recall (weighted)": round(rec, 4),
        "F1-score (weighted)": round(f1, 4),
    }


def print_section(title: str):
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


def _save_figure(fig: plt.Figure, filename: str):
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.show()
    return path


def plot_value_counts(
    df: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    order: list[str] | None = None):
    counts = df[column].value_counts(dropna=False)
    if order is not None:
        counts = counts.reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(counts.index.astype(str), counts.values, color="#2b6cb0")
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)

    for i, v in enumerate(counts.values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom", fontsize=9)

    plt.show()

    return _save_figure(fig, filename)


def plot_histogram(
    df: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    bins: int = 30,
    xlim: tuple[float, float] | None = None,
):
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(series.values, bins=bins, color="#38a169", edgecolor="white", alpha=0.9)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.25)
    if xlim is not None:
        ax.set_xlim(*xlim)
    plt.show()
    return _save_figure(fig, filename)


def plot_confusion_matrix_heatmap(cm_df: pd.DataFrame, title: str, filename: str):
    data = cm_df.values
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(data, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(cm_df.columns)), labels=cm_df.columns.tolist())
    ax.set_yticks(range(len(cm_df.index)), labels=cm_df.index.tolist())

    max_val = data.max() if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = int(data[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > max_val * 0.55 else "black",
                fontsize=10,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.show()
    return _save_figure(fig, filename)


def plot_metrics_bars(comparison: pd.DataFrame, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    comparison.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", ncol=2, frameon=True)
    plt.show()
    return _save_figure(fig, filename)


#Running the sentiment analysis
if __name__ == "__main__":

    # ---- Load & sample ----
    print_section("Loading Data")
    df_full = load_data(FULL_DATA_PATH)
    print(f"Full dataset size:  {len(df_full)}")
    print(f"Sentiment distribution:\n{df_full['sentiment_label'].value_counts().to_string()}")

    df = stratified_sample(df_full, SAMPLE_SIZE, RANDOM_SEED)
    print(f"\nStratified sample size: {len(df)}")
    print(f"Sample distribution:\n{df['sentiment_label'].value_counts().to_string()}")
    plot_value_counts(
        df,
        "sentiment_label",
        title="Sample: Sentiment Label Distribution",
        filename="sample_sentiment_label_distribution.png",
        order=LABELS,
    )

    # ---- VADER ----
    print_section("VADER Sentiment Analysis")
    df = run_vader(df)

    print("\nVADER compound score statistics:")
    print(df["vader_compound"].describe().to_string())
    plot_histogram(
        df,
        "vader_compound",
        title="VADER: Compound Score Distribution",
        filename="vader_compound_distribution.png",
        bins=40,
        xlim=(-1.0, 1.0),
    )

    print("\nVADER predicted label distribution:")
    print(df["vader_pred"].value_counts().to_string())
    plot_value_counts(
        df,
        "vader_pred",
        title="VADER: Predicted Label Distribution",
        filename="vader_pred_distribution.png",
        order=LABELS,
    )

    print("\nVADER Classification Report:")
    print(classification_report(df["sentiment_label"], df["vader_pred"],
                                labels=LABELS, zero_division=0))

    print("VADER Confusion Matrix (rows=actual, cols=predicted):")
    cm_v = confusion_matrix(df["sentiment_label"], df["vader_pred"], labels=LABELS)
    cm_v_df = pd.DataFrame(cm_v, index=LABELS, columns=LABELS)
    print(cm_v_df.to_string())
    plot_confusion_matrix_heatmap(
        cm_v_df,
        title="VADER: Confusion Matrix",
        filename="vader_confusion_matrix.png",
    )

    # ---- TextBlob ----
    print_section("TextBlob Sentiment Analysis")
    df = run_textblob(df)

    print("\nTextBlob Compound Score statistics:")
    print(df["tb_compound"].describe().to_string())
    plot_histogram(
        df,
        "tb_compound",
        title="TextBlob: Compound Score Distribution",
        filename="textblob_compound_distribution.png",
        bins=40,
        xlim=(-1.0, 1.0),
    )

    print("\nTextBlob predicted label distribution:")
    print(df["tb_pred"].value_counts().to_string())
    plot_value_counts(
        df,
        "tb_pred",
        title="TextBlob: Predicted Label Distribution",
        filename="textblob_pred_distribution.png",
        order=LABELS,
    )

    print("\nTextBlob Classification Report:")
    print(classification_report(df["sentiment_label"], df["tb_pred"],
                                labels=LABELS, zero_division=0))

    print("TextBlob Confusion Matrix (rows=actual, cols=predicted):")
    cm_t = confusion_matrix(df["sentiment_label"], df["tb_pred"], labels=LABELS)
    cm_t_df = pd.DataFrame(cm_t, index=LABELS, columns=LABELS)
    print(cm_t_df.to_string())
    plot_confusion_matrix_heatmap(
        cm_t_df,
        title="TextBlob: Confusion Matrix",
        filename="textblob_confusion_matrix.png",
    )

    # ---- Comparison table ----
    print_section("Model Comparison")
    vader_metrics = evaluate_model(df["sentiment_label"], df["vader_pred"], "VADER")
    tb_metrics = evaluate_model(df["sentiment_label"], df["tb_pred"], "TextBlob")
    comparison = pd.DataFrame([vader_metrics, tb_metrics])
    comparison = comparison.set_index("Model")
    print(comparison.to_string())
    plot_metrics_bars(
        comparison,
        title="Model Comparison (Overall Metrics)",
        filename="model_comparison_metrics.png",
    )

    # Per-class F1 breakdown
    print("\nPer-class F1-score:")
    per_class = []
    for label in LABELS:
        v_f1 = f1_score(df["sentiment_label"] == label, df["vader_pred"] == label)
        t_f1 = f1_score(df["sentiment_label"] == label, df["tb_pred"] == label)
        per_class.append({"Class": label, "VADER F1": round(v_f1, 4), "TextBlob F1": round(t_f1, 4)})
    per_class_df = pd.DataFrame(per_class).set_index("Class")
    print(per_class_df.to_string())
    plot_metrics_bars(
        per_class_df,
        title="Per-class F1-score Comparison",
        filename="per_class_f1_comparison.png",
    )

    # ---- Sample predictions ----
    print_section("Sample Predictions (first 10)")
    preview_cols = ["review_text_clean", "sentiment_label", "vader_compound",
                    "vader_pred", "tb_compound", "tb_pred"]
    for i, row in df[preview_cols].head(10).iterrows():
        print(f"\n--- Review {i+1} ---")
        print(f"  Text:      {row['review_text_clean'][:120]}...")
        print(f"  Actual:    {row['sentiment_label']}")
        print(f"  VADER:     {row['vader_pred']}  (compound={row['vader_compound']:.4f})")
        print(f"  TextBlob:  {row['tb_pred']}  (compound={row['tb_compound']:.4f})")

    # ---- Save results ----
    output_path = OUTPUT_DIR / "sentiment_lexicon_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    comparison_path = OUTPUT_DIR / "model_comparison.csv"
    comparison.to_csv(comparison_path)
    print(f"Comparison table saved to: {comparison_path}")

    per_class_path = OUTPUT_DIR / "per_class_f1.csv"
    per_class_df.to_csv(per_class_path)
    print(f"Per-class F1 saved to: {per_class_path}")
