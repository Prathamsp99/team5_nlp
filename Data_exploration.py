import pandas as pd
import matplotlib.pyplot as plt

# Load the JSONL file
df = pd.read_json('data/Gift_Cards.jsonl', lines=True)

# 1. Show the first 5 rows
print("First 5 rows:")
print(df.head())

# 2. Show column names and types
print("\nColumns and data types:")
print(df.dtypes)

# 3. Show basic statistics for all columns
print("\nSummary statistics (numeric):")
print(df.describe())

print("\nSummary statistics (object):")
print(df.describe(include=['object']))

# 4. Show number of missing values per column
print("\nMissing values per column:")
print(df.isnull().sum())

# 5. Check for duplicate rows
cols_for_duplicates = [col for col in df.columns if col != 'images']
print("\nNumber of duplicate rows (excluding 'images' column):")
print(df.duplicated(subset=cols_for_duplicates).sum())

# 6. Outlier detection for numeric columns (using IQR)
print("\nOutlier detection (numeric columns):")
numeric_cols = ['rating', 'timestamp', 'helpful_vote']
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)]
    print(f"{col}: {len(outliers)} outliers")

# 7. Categorical feature analysis
print("\nTop 10 value counts for categorical columns:")
categorical_cols = ['title', 'asin', 'parent_asin', 'user_id']
for col in categorical_cols:
    print(f"\nColumn: {col}")
    print(df[col].value_counts().head(10))

# 8. Text data analysis
print("\nSample text data:")
print(df['text'].head())

print("\nText length stats:")
text_lengths = df['text'].dropna().apply(len)
print(text_lengths.describe())


# Distribution of text length
text_lengths = df['text'].dropna().apply(len)
plt.figure(figsize=(8, 5))
plt.hist(text_lengths, bins=50, color='skyblue', edgecolor='black')
plt.title('Distribution of Review Text Lengths')
plt.xlabel('Text Length')
plt.ylabel('Frequency')
plt.show()

# Text length vs review ratings
plt.figure(figsize=(8, 5))
plt.boxplot([text_lengths[df['rating'] == r] for r in sorted(df['rating'].unique())],
            labels=sorted(df['rating'].unique()))
plt.title('Text Length vs Review Ratings')
plt.xlabel('Rating')
plt.ylabel('Text Length')
plt.show()
