# src/sentiment_analyzer.py

import pandas as pd
import numpy as np
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import timedelta

# --- Configuration (Path Handling) ---
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed') # New output folder

# Ensure processed data folder exists
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
DATA_FILE = os.path.join(DATA_DIR, 'BTC-USD_historical_data.csv')


def get_sentiment_score(text):
    """
    Uses VADER to calculate and return the compound sentiment score.
    Compound score ranges from -1 (most negative) to +1 (most positive).
    """
    analyzer = SentimentIntensityAnalyzer()
    vs = analyzer.polarity_scores(str(text))
    return vs['compound']


def run_sentiment_analysis(start_date='2024-01-01'):
    """
    Generates simulated news data and calculates daily sentiment scores.
    For a real-world application, this is where a news API would integrate.
    """
    print("\n--- Running Sentiment Analysis Simulation ---")

    # 1. Load historical dates (for alignment)
    try:
        df_price = pd.read_csv(DATA_FILE, index_col='Date', parse_dates=True)
    except FileNotFoundError:
        print(f"Error: Price data file not found at {DATA_FILE}. Cannot align sentiment.")
        return None
        
    df_price = df_price[df_price.index >= start_date]
    dates = df_price.index.normalize()

    # 2. Simulated News Headlines (Example Data)
    simulated_news = {
        # Negative examples
        dates[5]: ["Whale dumps huge volume, triggering major market fear.", "Regulators announce new crackdown on crypto exchanges."],
        dates[10]: ["Bitcoin correlation with S&P 500 fails, major divergence hits traders.", "Investor confidence collapses amid hacking fears."],
        # Positive examples
        dates[20]: ["Major bank announces BTC adoption for cross-border payments!", "El Salvador buys the dip, signaling institutional confidence."],
        dates[25]: ["New ETF approved, massive capital flows into Bitcoin market.", "BTC breaks key resistance level, next target is all-time high."],
        # Neutral/Mixed examples
        dates[30]: ["Bitcoin price stagnant after small weekend volatility. Traders wait for Fed meeting.", "Mining difficulty reaches new record high."],
    }
    
    # 3. Calculate Daily Sentiment Score
    sentiment_data = []
    
    for date in dates:
        date_str = date.strftime('%Y-%m-%d')
        headlines = simulated_news.get(date, [f"Bitcoin is trading sideways on {date_str}."]) # Default neutral headline
        
        # Calculate score for all headlines on that day and take the average
        scores = [get_sentiment_score(h) for h in headlines]
        avg_score = np.mean(scores)
        
        sentiment_data.append({'Date': date, 'Sentiment_Score': avg_score})

    df_sentiment = pd.DataFrame(sentiment_data).set_index('Date')
    
    # 4. Save the processed sentiment data
    output_path = os.path.join(PROCESSED_DATA_DIR, 'daily_sentiment.csv')
    df_sentiment.to_csv(output_path, index=True)
    print(f"✅ Daily sentiment data saved to: {output_path}")
    
    return df_sentiment

if __name__ == '__main__':
    # Analyze sentiment for data since the beginning of 2024
    sentiment_df = run_sentiment_analysis()
    
    if sentiment_df is not None:
        print("\nSentiment Data Head:")
        print(sentiment_df.head())
        print("\nSentiment Data Tail:")
        print(sentiment_df.tail())