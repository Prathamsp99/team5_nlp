import pandas as pd
from pathlib import Path
import re
import html
import random
import matplotlib.pyplot as plt
import nltk

from nltk.corpus import wordnet, stopwords
from nltk import pos_tag, word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Gift_Cards.jsonl"


def ensure_nltk_resources():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("corpora/stopwords", "stopwords"),
    ]

    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name)


def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load Amazon review dataset stored in JSON Lines format (.jsonl).
    Each line is one JSON object (one review).
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_json(path, lines=True)
    return df


def rating_to_sentiment(r: int) -> str:
    """
    Convert star ratings into sentiment labels.
    1-2 = negative, 3 = neutral, 4-5 = positive
    """
    if r in (1, 2):
        return "negative"
    if r == 3:
        return "neutral"
    return "positive"


def clean_review_text(text: str) -> str:
    """
    Clean review text by:
    - decoding HTML entities
    - removing URLs
    - removing HTML tags
    - normalizing whitespace
    """
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text



def get_wordnet_pos(treebank_tag: str):
    """
    Map POS tags from NLTK format to WordNet format.
    """
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("N"):
        return wordnet.NOUN
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return None


def match_case(original: str, replacement: str) -> str:
    """
    Preserve original casing style.
    """
    if original.isupper():
        return replacement.upper()
    if original.istitle():
        return replacement.title()
    return replacement.lower()


def get_synonym(word: str, wn_pos):
   
    if wn_pos is None:
        return None

    synonyms = set()

    for syn in wordnet.synsets(word, pos=wn_pos):
        for lemma in syn.lemmas():
            candidate = lemma.name().replace("_", " ").strip()
            if candidate.lower() != word.lower():
                synonyms.add(candidate)

    # prefer one-word replacements to avoid weird detokenization issues
    one_word_synonyms = [s for s in synonyms if " " not in s]
    if one_word_synonyms:
        return random.choice(one_word_synonyms)

    return None


def augment_text_with_synonyms(text: str, used_texts: set, max_replacements: int = 2, max_attempts: int = 10):
    """
    Create a new review text by replacing a small number of content words
    with WordNet synonyms. Avoid returning duplicates.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    stop_words = set(stopwords.words("english"))
    protected_words = {"not", "no", "never", "n't"}
    detokenizer = TreebankWordDetokenizer()

    for _ in range(max_attempts):
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)

        candidate_positions = []

        for i, (token, tag) in enumerate(tagged):
            token_clean = re.sub(r"[^A-Za-z]", "", token)

            if not token_clean:
                continue
            if token_clean.lower() in stop_words:
                continue
            if token_clean.lower() in protected_words:
                continue
            if len(token_clean) < 4:
                continue
            if any(char.isdigit() for char in token_clean):
                continue

            wn_pos = get_wordnet_pos(tag)
            if wn_pos is None:
                continue

            synonym = get_synonym(token_clean, wn_pos)
            if synonym:
                candidate_positions.append((i, token, synonym))

        if not candidate_positions:
            return None

        random.shuffle(candidate_positions)
        replacements_to_make = min(max_replacements, len(candidate_positions))
        chosen = candidate_positions[:replacements_to_make]

        new_tokens = tokens[:]
        replaced_any = False

        for i, original_token, synonym in chosen:
            replacement = match_case(original_token, synonym)
            if replacement.lower() != original_token.lower():
                new_tokens[i] = replacement
                replaced_any = True

        if not replaced_any:
            continue

        augmented_text = detokenizer.detokenize(new_tokens)
        augmented_text = re.sub(r"\s+", " ", augmented_text).strip()

        if augmented_text and augmented_text != text and augmented_text not in used_texts:
            return augmented_text

    return None


def create_balanced_dataset_nlp(
    df: pd.DataFrame,
    label_col: str = "sentiment_label",
    text_col: str = "review_text_clean",
    random_state: int = 42
) -> pd.DataFrame:
    """
    Balance the dataset with a hybrid strategy:
    - use the MEDIAN class count as target
    - downsample the majority class without duplicates
    - augment minority classes using synonym-based NLP augmentation
    This avoids duplicated rows and avoids creating an extremely large synthetic dataset.
    """
    random.seed(random_state)

    class_counts = df[label_col].value_counts()
    target_count = int(class_counts.median())

    print("\nOriginal class counts:")
    print(class_counts)
    print(f"\nTarget count per class (median strategy): {target_count}")

    used_texts = set(df[text_col].astype(str))
    balanced_parts = []

    for label in ["negative", "neutral", "positive"]:
        class_df = df[df[label_col] == label].copy()
        class_df["is_augmented"] = False
        current_count = len(class_df)

        print(f"\nProcessing class: {label}")
        print(f"Current count: {current_count}")

        # Majority class -> downsample
        if current_count > target_count:
            class_balanced = class_df.sample(
                n=target_count,
                replace=False,
                random_state=random_state
            ).copy()

            class_balanced["is_augmented"] = False
            print(f"Downsampled to: {len(class_balanced)}")
            balanced_parts.append(class_balanced)
            continue

        # Exact target -> keep as-is
        if current_count == target_count:
            print("No balancing needed.")
            balanced_parts.append(class_df)
            continue

        # Minority class -> augment
        needed = target_count - current_count
        print(f"Need to generate: {needed} augmented samples")

        augmented_rows = []
        attempts = 0
        max_total_attempts = needed * 25

        source_rows = class_df.sample(
            frac=1,
            replace=True,
            random_state=random_state
        ).reset_index(drop=True)

        src_index = 0

        while len(augmented_rows) < needed and attempts < max_total_attempts:
            source_row = source_rows.iloc[src_index % len(source_rows)]
            source_text = source_row[text_col]

            new_text = augment_text_with_synonyms(
                text=source_text,
                used_texts=used_texts,
                max_replacements=2,
                max_attempts=8
            )

            if new_text:
                new_row = source_row.copy()
                new_row["review_text"] = new_text
                new_row["review_text_clean"] = new_text
                new_row["text_len"] = len(new_text)
                new_row["is_augmented"] = True

                augmented_rows.append(new_row)
                used_texts.add(new_text)

            src_index += 1
            attempts += 1

        if len(augmented_rows) < needed:
            print(f"Warning: only generated {len(augmented_rows)} unique augmented samples out of {needed}")

        augmented_df = pd.DataFrame(augmented_rows)
        class_balanced = pd.concat([class_df, augmented_df], ignore_index=True)

        print(f"Final count for {label}: {len(class_balanced)}")
        print(f"Augmented rows added: {class_balanced['is_augmented'].sum()}")

        balanced_parts.append(class_balanced)

    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return balanced_df


if __name__ == "__main__":
    ensure_nltk_resources()

    df = load_dataset(DATA_PATH)

    print("Loaded dataset")
    print("Shape (rows, cols):", df.shape)
    print("Columns:", list(df.columns))

    print("\nFirst 3 rows:")
    print(df.head(3))
    print("Original Shape:", df.shape)

    # Remove duplicate rows
    cols_for_duplicates = [col for col in df.columns if col != "images"]
    before_dups = df.shape[0]

    df = df.drop_duplicates(subset=cols_for_duplicates)

    after_dups = df.shape[0]
    print("Duplicates removed:", before_dups - after_dups)

    # Remove empty or missing reviews
    before_text_clean = df.shape[0]

    df = df[df["text"].notna()]
    df = df[df["text"].str.strip() != ""]

    after_text_clean = df.shape[0]
    print("Empty/blank reviews removed:", before_text_clean - after_text_clean)

    df = df.reset_index(drop=True)

    print("Cleaned Shape:", df.shape)

    # Keep only required raw columns
    selected_cols = [
        "title",
        "text",
        "parent_asin",
        "asin",
        "rating"
    ]
    df = df[selected_cols].copy()

    # Create sentiment label from rating
    df["sentiment_label"] = df["rating"].astype(int).apply(rating_to_sentiment)

    # Count reviews per parent_asin
    reviews_per_parent = df["parent_asin"].value_counts().sort_values(ascending=False)
    print(f"\nTotal unique parent products: {len(reviews_per_parent)}")
    print("\nTop 10 parent products by review count:")
    print(reviews_per_parent.head(10))

    # Count reviews per asin
    reviews_per_asin = df["asin"].value_counts().sort_values(ascending=False)
    print(f"\nTotal unique product variants: {len(reviews_per_asin)}")
    print("\nTop 10 product variants by review count:")
    print(reviews_per_asin.head(10))

    # Create visualizations
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    top_n = 15

    reviews_per_parent.head(top_n).sort_values().plot(
        kind="barh",
        ax=axes[0],
        color="blue",
        edgecolor="black"
    )
    axes[0].set_xlabel("Number of Reviews", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Parent Product (parent_asin)", fontsize=12, fontweight="bold")
    axes[0].set_title(f"Top {top_n} Parent Products by Review Count", fontsize=14, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    reviews_per_asin.head(top_n).sort_values().plot(
        kind="barh",
        ax=axes[1],
        color="red",
        edgecolor="black"
    )
    axes[1].set_xlabel("Number of Reviews", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Product Variant (asin)", fontsize=12, fontweight="bold")
    axes[1].set_title(f"Top {top_n} Product Variants by Review Count", fontsize=14, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nReviews per Parent Product:")
    print(f"  Mean: {reviews_per_parent.mean():.2f}")
    print(f"  Median: {reviews_per_parent.median():.2f}")
    print(f"  Std Dev: {reviews_per_parent.std():.2f}")

    print("\nReviews per Product Variant:")
    print(f"  Mean: {reviews_per_asin.mean():.2f}")
    print(f"  Median: {reviews_per_asin.median():.2f}")
    print(f"  Std Dev: {reviews_per_asin.std():.2f}")

    # Create final text field for sentiment input
    df["review_text"] = df["text"].astype(str).str.strip()

    print("\nSentiment distribution (counts):")
    print(df["sentiment_label"].value_counts())

    # Visualization 1: Rating distribution
    plt.figure(figsize=(8, 5))
    df["rating"].value_counts().sort_index().plot(
        kind="bar",
        edgecolor="black"
    )
    plt.title("Distribution of Review Ratings", fontsize=14, fontweight="bold")
    plt.xlabel("Star Rating")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Visualization 2: Sentiment label distribution
    sentiment_order = ["negative", "neutral", "positive"]
    df["sentiment_label"].value_counts().reindex(sentiment_order).plot(
        kind="bar",
        figsize=(8, 5),
        edgecolor="black"
    )
    plt.title("Distribution of Sentiment Labels", fontsize=14, fontweight="bold")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("\nSample review_text:")
    print(df["review_text"].head(3))

    # Apply text cleaning
    df["review_text_clean"] = df["review_text"].apply(clean_review_text)

    print("\nBefore/After cleaning samples:")
    for i in range(3):
        print(f"\n--- Sample {i + 1} ---")
        print("Before:", df.loc[i, "review_text"])
        print("After: ", df.loc[i, "review_text_clean"])

    # Analyze text length and check for outliers
    df["text_len"] = df["review_text_clean"].apply(len)

    print("\nText length stats:")
    print(df["text_len"].describe())

    # Visualization 3: Text length distribution
    plt.figure(figsize=(10, 5))
    plt.hist(df["text_len"], bins=50, edgecolor="black")
    plt.title("Distribution of Review Text Length", fontsize=14, fontweight="bold")
    plt.xlabel("Text Length (characters)")
    plt.ylabel("Frequency")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Define outliers using IQR method
    Q1 = df["text_len"].quantile(0.25)
    Q3 = df["text_len"].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[df["text_len"] > upper_bound]

    print("\nText length outliers:")
    print("Upper bound (IQR rule):", int(upper_bound))
    print("Number of outlier reviews:", outliers.shape[0])
    print("\nLongest 3 review lengths:")
    print(outliers["text_len"].sort_values(ascending=False).head(3).to_string(index=False))

    # Feature column analysis
    print("\n" + "=" * 60)
    print("FEATURE COLUMN ANALYSIS")
    print("=" * 60)

    print("\n1. Numeric Column Summary:")
    numeric_cols = ["rating", "text_len"]
    print(df[numeric_cols].describe())

    print("\n2. Missing Values in Key Columns:")
    feature_cols = [
        "title",
        "text",
        "parent_asin",
        "asin",
        "rating",
        "sentiment_label",
        "review_text_clean",
        "text_len"
    ]
    print(df[feature_cols].isnull().sum())

    print("\n3. Unique Product Counts:")
    print("Unique parent_asin:", df["parent_asin"].nunique())
    print("Unique asin:", df["asin"].nunique())

    # Create balanced dataset using NLP augmentation instead of duplicate oversampling
    balanced_df = create_balanced_dataset_nlp(
        df,
        label_col="sentiment_label",
        text_col="review_text_clean",
        random_state=42
    )

    print("\nBalanced sentiment distribution:")
    print(balanced_df["sentiment_label"].value_counts())

    print("\nAugmented sample counts by class:")
    print(
        balanced_df.groupby("sentiment_label")["is_augmented"]
        .sum()
        .astype(int)
    )

    # Print 3 samples per class after balancing
    print("\n" + "=" * 60)
    print("SAMPLE REVIEWS AFTER NLP BALANCING")
    print("=" * 60)

    sentiment_classes = ["positive", "negative", "neutral"]

    for sentiment in sentiment_classes:
        print(f"\n--- {sentiment.upper()} REVIEWS ---")

        samples = balanced_df[balanced_df["sentiment_label"] == sentiment].sample(
            3,
            random_state=42
        )

        for i, row in enumerate(samples.itertuples(), 1):
            print(f"\nSample {i}:")
            print(f"Augmented: {row.is_augmented}")
            print(row.review_text_clean)

    # Visualization 4: Balanced sentiment distribution
    balanced_df["sentiment_label"].value_counts().reindex(sentiment_order).plot(
        kind="bar",
        figsize=(8, 5),
        edgecolor="black"
    )
    plt.title("Balanced Sentiment Label Distribution (NLP Augmentation)", fontsize=14, fontweight="bold")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Save preprocessed datasets
    OUTPUT_DIR = BASE_DIR / "outputs"
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Save full processed file
    full_out_path = OUTPUT_DIR / "giftcards_preprocessed_full.csv"
    df.to_csv(full_out_path, index=False)

    # Save original model input version
    model_df = df[["rating", "sentiment_label", "review_text_clean"]].copy()
    model_out_path = OUTPUT_DIR / "giftcards_preprocessed_model_input.csv"
    model_df.to_csv(model_out_path, index=False)

    # Save balanced model input version
    balanced_model_df = balanced_df[["rating", "sentiment_label", "review_text_clean", "is_augmented"]].copy()
    balanced_model_out_path = OUTPUT_DIR / "giftcards_preprocessed_model_input_balanced_nlp.csv"
    balanced_model_df.to_csv(balanced_model_out_path, index=False)

    print("\nSaved files")
    print("Full preprocessed file:", full_out_path)
    print("Model input file:", model_out_path)
    print("Balanced NLP model input file:", balanced_model_out_path)

    print("\nModel input preview:")
    print(model_df.head(3))

    print("\nBalanced NLP model input preview:")
    print(balanced_model_df.head(3))