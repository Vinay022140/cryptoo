import yfinance as yf
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
import joblib

# --- Configuration (Path Handling is now Robust) ---
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

TICKER = 'BTC-USD'
START_DATE = '2018-01-01'

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def fetch_raw_data(ticker=TICKER, start_date=START_DATE):
    """
    Fetches historical price data using yfinance and returns the raw DataFrame.
    (Removed file saving from this function)
    """
    end_date = pd.Timestamp.today().strftime('%Y-%m-%d')
    
    print(f"Fetching RAW data for {ticker} from {start_date} to {end_date}...")
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        
        if isinstance(data, tuple):
            data = data[0]
        
        if data.empty:
            print(f"Error: No data returned for {ticker}.")
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [col[0].replace(' ', '_') for col in data.columns]
        else:
            data.columns = data.columns.str.replace(' ', '_')
        
        print("✅ Raw data download complete.")
        return data
        
    except Exception as e:
        print(f"An unexpected error occurred during data fetching: {e}")
        return None


def preprocess_data(df: pd.DataFrame, target_col: str = 'Close'):
    """
    Performs standard preprocessing, scaling, and saves the scaler object.
    """
    if df is None or df.empty:
        print("Preprocessing skipped: DataFrame is empty or None.")
        return None, None
    
    df = df.dropna()
    
    df['Daily_Return'] = df[target_col].pct_change()
    df['Price_Range'] = df['High'] - df['Low']
    
    df = df.dropna() 
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    if target_col in df.columns:
        scaled_data = scaler.fit_transform(df[target_col].values.reshape(-1, 1))
        df[f'{target_col}_Scaled'] = scaled_data
    else:
        print(f"Error: Target column '{target_col}' not found after cleaning.")
        return None, None
    
    # Save the scaler object
    scaler_path = os.path.join(MODEL_DIR, 'price_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✅ Scaler object saved to: {scaler_path}")
    
    print("✅ Data Preprocessing Complete: Returns calculated and 'Close' price scaled.")
    return df, scaler

# --- Main execution block to test and FINAL SAVE the handler ---
if __name__ == '__main__':
    print("--- Running Data Handler Test ---")
    
    # 1. Fetch RAW Data (no file save here)
    raw_data = fetch_raw_data(TICKER)
    
    if raw_data is not None:
        # 2. Preprocess Data (Scales the data and saves the scaler object)
        processed_df, price_scaler = preprocess_data(raw_data)
        
        if processed_df is not None:
            # 3. FINAL SAVE: Save the PROCESSED DataFrame with the new scaled column
            file_path = os.path.join(DATA_DIR, f'{TICKER}_historical_data.csv')
            processed_df.to_csv(file_path, index=True) 
            print(f"✅ FINAL PROCESSED DATA saved to: {file_path}")
            
            print("\nProcessed Data Head (including Scaled Price):")
            print(processed_df.tail())
            print("\nColumns and Data Types:")
            processed_df.info()