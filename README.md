# Sentiment Analysis Task

This repository contains a simple Python script to analyze and visualize sentiment patterns in social media data. The dataset can be downloaded from the following link:

https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%204

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- textblob
- requests  # used to download dataset automatically if not present

Install dependencies using pip:

```bash
pip install pandas numpy matplotlib seaborn textblob
python -m textblob.download_corpora
```

## Usage

By default the script will attempt to download `social_media_data.csv` from the project GitHub if it is not already present in the working directory. You can still provide your own file by placing it in the same folder or changing the path in `sentiment_analysis.py`.

Run the script:

```bash
python sentiment_analysis.py
```

The script will compute sentiment polarity for each text entry, classify sentiments as negative/neutral/positive, and produce summary plots.
