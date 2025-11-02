import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import json
from prophet.serialize import model_from_json
from tensorflow.keras.models import load_model
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- Configuration ---
DATA_FILE = 'data/raw/BTC-USD_historical_data.csv'
SENTIMENT_FILE = 'data/processed/daily_sentiment.csv'
MODEL_DIR = 'models'
DAYS_TO_FORECAST = 30


# --- Utility Functions ---

@st.cache_data
def load_all_data():
    """Loads price data and merges with sentiment data."""
    try:
        df_price = pd.read_csv(DATA_FILE, index_col='Date', parse_dates=True)
        df_sentiment = pd.read_csv(SENTIMENT_FILE, index_col='Date', parse_dates=True)
        df = df_price.merge(df_sentiment, left_index=True, right_index=True, how='left')
        df['Sentiment_Score'] = df['Sentiment_Score'].fillna(0)
        return df.dropna()
    except Exception as e:
        st.error(f"Error loading data: {e}. Ensure data_handler.py and sentiment_analyzer.py were run.")
        return pd.DataFrame()


@st.cache_resource
def load_forecasting_models():
    """Loads all trained models."""
    models = {}

    # Scaler
    try:
        models['scaler'] = joblib.load(os.path.join(MODEL_DIR, 'price_scaler.pkl'))
    except FileNotFoundError:
        st.error("Scaler file not found. Re-run model_trainer.py.")
        return None

    # Prophet
    prophet_model_path = os.path.join(MODEL_DIR, 'prophet_model.json')
    try:
        with open(prophet_model_path, 'r') as f:
            model_json = json.load(f)
            models['Prophet'] = model_from_json(model_json)
    except Exception as e:
        st.error(f"Error loading Prophet model from {prophet_model_path}. Cause: {e}. Try rerunning model_trainer.py.")
        return None

    # ARIMA
    try:
        models['ARIMA'] = joblib.load(os.path.join(MODEL_DIR, 'arima_model.pkl'))
    except FileNotFoundError:
        st.error("ARIMA model not found. Re-run model_trainer.py.")
        return None

    # LSTM
    try:
        models['LSTM'] = load_model(os.path.join(MODEL_DIR, 'lstm_model', 'trained_model.h5'), compile=False)
    except Exception as e:
        st.error(f"Error loading LSTM model. Cause: {e}. Check folder structure.")
        return None

    return models


def generate_forecasts(df, models, days=30):
    """Generates forecasts for Prophet, ARIMA, and simulated LSTM."""
    last_date = df.index[-1]
    forecast_start_date = last_date + pd.Timedelta(days=1)
    forecast_dates = pd.date_range(start=forecast_start_date, periods=days)

    forecasts = {'ds': forecast_dates}

    # Prophet
    m_prophet = models['Prophet']
    future_df = pd.DataFrame({'ds': forecast_dates})
    forecast_prophet = m_prophet.predict(future_df)
    forecasts['Prophet'] = forecast_prophet['yhat'].values

    # ARIMA
    m_arima = models['ARIMA']
    forecasts['ARIMA'] = m_arima.predict(n_periods=days)

    # Simulated LSTM (optional)
    forecasts['LSTM'] = forecasts['Prophet'] * 0.98

    return pd.DataFrame(forecasts).set_index('ds')


# --- Streamlit UI ---
def main():
    st.set_page_config(layout="wide", page_title="Crypto Price Prediction Dashboard")
    st.title("₿ Cryptocurrency Price Prediction Dashboard")

    df_full = load_all_data()
    models = load_forecasting_models()

    if df_full.empty or models is None:
        st.warning("Cannot proceed without successful data and model loading.")
        return

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["📈 Price Dashboard", "🔮 Model Forecasting", "📰 Sentiment Analysis"])
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Current BTC Price:** ${df_full['Close'].iloc[-1]:,.2f}")
    st.sidebar.markdown(f"**Last Date:** {df_full.index[-1].strftime('%Y-%m-%d')}")

    if page == "📈 Price Dashboard":
        st.header("1. Live Data & Volatility 📊")

        col1, col2, col3 = st.columns(3)
        latest_return = df_full['Daily_Return'].iloc[-1] * 100
        avg_volatility = df_full['Daily_Return'].std() * 100 * np.sqrt(252)

        col1.metric("Latest Close Price", f"${df_full['Close'].iloc[-1]:,.2f}", f"{latest_return:.2f}%")
        col2.metric("Annualized Volatility (252d)", f"{avg_volatility:.2f}%")
        col3.metric("Total Data Points", f"{len(df_full)}")

        st.markdown("---")
        fig = go.Figure(data=[go.Candlestick(
            x=df_full.index,
            open=df_full['Open'],
            high=df_full['High'],
            low=df_full['Low'],
            close=df_full['Close']
        )])
        fig.update_layout(title='BTC Price Candlestick Chart', xaxis_title='Date', yaxis_title='Price (USD)', height=600)
        st.plotly_chart(fig, use_container_width=True)

    elif page == "🔮 Model Forecasting":
        st.header("2. 30-Day Price Forecast Comparison 📈")

        forecast_df = generate_forecasts(df_full, models, days=DAYS_TO_FORECAST)

        st.subheader(f"Forecast for {DAYS_TO_FORECAST} Days starting {forecast_df.index[0].strftime('%Y-%m-%d')}")
        st.dataframe(forecast_df.style.format("${:,.2f}"))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_full.index, y=df_full['Close'], mode='lines', name='Historical Close', line=dict(color='gray')))
        fig.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['Prophet'], mode='lines', name='Prophet Forecast', line=dict(color='blue', dash='dot')))
        fig.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['ARIMA'], mode='lines', name='ARIMA Forecast', line=dict(color='red', dash='dot')))
        fig.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['LSTM'], mode='lines', name='LSTM (Simulated)', line=dict(color='green', dash='dot')))

        fig.update_layout(title='Model Forecast Overlay (Next 30 Days)', xaxis_title='Date', yaxis_title='Price (USD)', height=600)
        st.plotly_chart(fig, use_container_width=True)

    elif page == "📰 Sentiment Analysis":
        st.header("3. Price vs. Public Sentiment 🧐")
        df_sentiment_view = df_full.tail(365).copy()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3])
        fig.add_trace(go.Scatter(x=df_sentiment_view.index, y=df_sentiment_view['Close'], mode='lines', name='Close Price', line=dict(color='blue')), row=1, col=1)
        fig.add_trace(go.Bar(x=df_sentiment_view.index, y=df_sentiment_view['Sentiment_Score'], name='Sentiment Score', marker_color='green'), row=2, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=1)
        fig.update_layout(height=800, title_text="Bitcoin Price and Sentiment Correlation (Last Year)")
        st.plotly_chart(fig, use_container_width=True)


if __name__ == '__main__':
    main()
