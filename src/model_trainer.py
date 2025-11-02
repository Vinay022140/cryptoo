import pandas as pd
import numpy as np
import os
import json
import joblib

from prophet import Prophet
from prophet.serialize import model_to_json  # ✅ official serialization
from pmdarima import auto_arima
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# --- Global Configuration ---
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
DATA_FILE = os.path.join(PROJECT_ROOT, 'data', 'raw', 'BTC-USD_historical_data.csv')

DAYS_TO_FORECAST = 30
LOOK_BACK = 60
LSTM_EPOCHS = 20
LSTM_BATCH_SIZE = 32
SPLIT_RATIO = 0.8

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, 'lstm_model'), exist_ok=True)


# --- Utility Functions ---

def load_data(file_path):
    """Loads data and attempts to load the scaler object."""
    try:
        df = pd.read_csv(file_path, index_col='Date', parse_dates=True)

        if 'Close_Scaled' not in df.columns:
            print("❌ ERROR: 'Close_Scaled' column not found in CSV. Run data_handler.py first.")
            return None, None

        scaler_path = os.path.join(MODEL_DIR, 'price_scaler.pkl')
        if not os.path.exists(scaler_path):
            print("❌ ERROR: Scaler file not found. Run data_handler.py first.")
            return None, None

        scaler = joblib.load(scaler_path)
        return df.dropna(), scaler

    except FileNotFoundError:
        print(f"❌ Data file not found at {file_path}. Run data_handler.py first.")
        return None, None
    except Exception as e:
        print(f"⚠️ Unexpected error during data loading: {e}")
        return None, None


# --- 1. Prophet Model ---
def train_and_forecast_prophet(df: pd.DataFrame, days_to_forecast: int = DAYS_TO_FORECAST):
    """Trains the Prophet model and generates a future forecast."""
    print("\n--- Training Prophet Model ---")

    prophet_df = df.reset_index()[['Date', 'Close']]
    prophet_df.columns = ['ds', 'y']

    model = Prophet(daily_seasonality=True, yearly_seasonality=True)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=days_to_forecast)
    forecast = model.predict(future)

    # ✅ Use Prophet’s official serializer
    model_path = os.path.join(MODEL_DIR, 'prophet_model.json')
    with open(model_path, 'w') as f:
        json.dump(model_to_json(model), f)
    print(f"✅ Prophet model saved to: {model_path}")

    future_forecast = forecast[['ds', 'yhat']].tail(days_to_forecast)
    return future_forecast


# --- 2. LSTM Model ---
def create_lstm_sequences(data: np.ndarray, look_back: int = LOOK_BACK):
    """Creates time-step sequences (X) and targets (Y) for LSTM."""
    X, Y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:(i + look_back), 0])
        Y.append(data[i + look_back, 0])
    return np.array(X), np.array(Y)


def train_and_forecast_lstm(df: pd.DataFrame, scaler: MinMaxScaler, days_to_forecast: int = DAYS_TO_FORECAST):
    """Trains the LSTM model and generates a future forecast."""
    print("\n--- Training LSTM Model ---")

    scaled_data = df['Close_Scaled'].values.reshape(-1, 1)
    X, Y = create_lstm_sequences(scaled_data, LOOK_BACK)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    train_size = int(len(X) * SPLIT_RATIO)
    X_train, X_test = X[:train_size], X[train_size:]
    Y_train, Y_test = Y[:train_size], Y[train_size:]

    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=(LOOK_BACK, 1)),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=1)
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    model.fit(
        X_train, Y_train,
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH_SIZE,
        validation_data=(X_test, Y_test),
        callbacks=[early_stop],
        verbose=0
    )

    print("✅ LSTM Training Complete.")
    model.save(os.path.join(MODEL_DIR, 'lstm_model', 'trained_model.h5'))
    print(f"✅ LSTM model saved to: {os.path.join(MODEL_DIR, 'lstm_model')}")

    # Forecast
    last_sequence = scaled_data[-LOOK_BACK:]
    future_predictions_scaled = []
    current_input = last_sequence

    for _ in range(days_to_forecast):
        input_for_pred = current_input.reshape(1, LOOK_BACK, 1)
        predicted_day_scaled = model.predict(input_for_pred, verbose=0)[0, 0]
        future_predictions_scaled.append(predicted_day_scaled)
        current_input = np.append(current_input[1:], [[predicted_day_scaled]], axis=0)

    future_predictions_real = scaler.inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1)).flatten()

    forecast_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days_to_forecast)
    forecast_df = pd.DataFrame({'ds': forecast_dates, 'yhat': future_predictions_real})

    print("✅ LSTM Forecasting Complete.")
    return forecast_df


# --- 3. ARIMA Model ---
def train_and_forecast_arima(df: pd.DataFrame, days_to_forecast: int = DAYS_TO_FORECAST):
    """Trains the Auto ARIMA model and forecasts."""
    print("\n--- Training Auto-ARIMA Model ---")

    series = df['Close']
    train_size = int(len(series) * 0.9)
    train_data = series.iloc[:train_size]

    model_fit = auto_arima(
        train_data,
        start_p=1, start_q=1,
        max_p=5, max_q=5,
        m=7,
        start_P=0, seasonal=True,
        d=None, D=1,
        trace=False, error_action='ignore', suppress_warnings=True,
        stepwise=True
    )

    future_forecast = model_fit.predict(n_periods=days_to_forecast)
    forecast_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days_to_forecast)
    forecast_df = pd.DataFrame({'ds': forecast_dates, 'yhat': future_forecast})

    model_path = os.path.join(MODEL_DIR, 'arima_model.pkl')
    joblib.dump(model_fit, model_path)
    print(f"✅ ARIMA model saved to: {model_path}")

    return forecast_df


# --- Main Execution ---
if __name__ == '__main__':
    print("--- Running Model Trainer ---")
    full_df, price_scaler = load_data(DATA_FILE)

    if full_df is not None and price_scaler is not None:
        prophet_forecast_df = train_and_forecast_prophet(full_df)
        print("Prophet 30-Day Forecast:\n", prophet_forecast_df.tail())

        lstm_forecast_df = train_and_forecast_lstm(full_df, price_scaler)
        print("LSTM 30-Day Forecast:\n", lstm_forecast_df.tail())

        arima_forecast_df = train_and_forecast_arima(full_df)
        print("ARIMA 30-Day Forecast:\n", arima_forecast_df.tail())

        print("\n✅ All models trained and forecasts generated successfully.")
    else:
        print("❌ Data or scaler not found. Please check your setup.")
