import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# We'll use TextBlob for simple sentiment scoring
from textblob import TextBlob

# Configuration for plots
sns.set(style="whitegrid")


def load_dataset(path: str) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    df = pd.read_csv(path)
    return df


def compute_sentiment(text: str) -> float:
    """Compute sentiment polarity for a given text using TextBlob."""
    try:
        blob = TextBlob(str(text))
        return blob.sentiment.polarity
    except Exception:
        return np.nan


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic preprocessing on the DataFrame."""
    # Convert all text columns to string and strip
    text_cols = [col for col in df.columns if df[col].dtype == object]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
    return df


def analyze_sentiment(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    """Add a polarity column based on the specified text column."""
    df = df.copy()
    df['polarity'] = df[text_column].apply(compute_sentiment)
    # classify
    df['sentiment'] = pd.cut(df['polarity'], bins=[-1.0, -0.05, 0.05, 1.0], 
                              labels=['negative', 'neutral', 'positive'])
    return df


def plot_distribution(df: pd.DataFrame, output_file: str = None):
    """Plot overall sentiment distribution and optionally save to file."""
    plt.figure(figsize=(8,6))
    sns.countplot(x='sentiment', data=df, order=['negative','neutral','positive'], palette='coolwarm')
    plt.title('Sentiment Distribution')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.tight_layout()
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Sentiment distribution chart saved to {output_file}")
    plt.show()


def plot_polarity_hist(df: pd.DataFrame, output_file: str = None):
    """Plot polarity histogram and optionally save to file."""
    plt.figure(figsize=(8,6))
    sns.histplot(df['polarity'].dropna(), bins=30, kde=True, color='purple')
    plt.title('Polarity Histogram')
    plt.xlabel('Polarity')
    plt.ylabel('Frequency')
    plt.tight_layout()
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Polarity histogram saved to {output_file}")
    plt.show()


import os
import requests

def export_results(df: pd.DataFrame, output_csv: str):
    """Export analyzed results to a CSV file."""
    df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")


def create_sample_dataset(dest_path: str):
    """Create a sample social media dataset for demonstration."""
    sample_data = {
        'text': [
            'I love this product! Best purchase ever.',
            'Terrible experience, very disappointed.',
            'It is what it is, average quality.',
            'Amazing service and fast delivery!',
            'Not worth the money at all.',
            'Pretty good, would recommend to friends.',
            'Waste of time and effort.',
            'Outstanding quality, extremely happy!',
            'Okay product, nothing special.',
            'Absolutely horrible customer service.',
            'Great value for money!',
            'Disappointing and broken on arrival.',
            'Just average, nothing remarkable.',
            'Love the design and functionality!',
            'Complete disaster, return requested.',
        ]
    }
    df = pd.DataFrame(sample_data)
    df.to_csv(dest_path, index=False)
    print(f"Sample dataset created at {dest_path}")


def download_dataset(url: str, dest_path: str):
    """Download a dataset from the given URL if it doesn't exist locally."""
    if os.path.exists(dest_path):
        print(f"File already exists at {dest_path}, skipping download.")
        return
    print(f"Attempting to download dataset from {url}...")
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        with open(dest_path, 'wb') as f:
            f.write(r.content)
        print("Download complete.")
    except Exception as e:
        print(f"Download failed ({e}). Creating sample dataset instead...")
        create_sample_dataset(dest_path)


def main():
    # Example dataset path; adjust as needed
    path = 'social_media_data.csv'
    # URL to raw CSV on GitHub (update if the filename or path changes)
    github_url = (
        'https://raw.githubusercontent.com/Prodigy-InfoTech/data-science-datasets/main/Task%204/'
        'social_media_data.csv'
    )

    # download if missing
    download_dataset(github_url, path)

    df = load_dataset(path)
    df = preprocess(df)
    # assume there's a column named 'text' or similar
    text_col = 'text' if 'text' in df.columns else df.columns[0]
    df = analyze_sentiment(df, text_col)

    print(df.head())
    print("\n" + "="*50)
    print("Sentiment Summary:")
    print("="*50)
    print(df['sentiment'].value_counts())
    print("="*50 + "\n")

    # Save results to CSV
    export_results(df, 'sentiment_analysis_results.csv')

    # Save plots as images
    plot_distribution(df, 'sentiment_distribution.png')
    plot_polarity_hist(df, 'polarity_histogram.png')
    
    print("\nAll results saved to your folder!")


if __name__ == '__main__':
    main()
