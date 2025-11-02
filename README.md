# 🪙 CoinSight: Deep Learning Cryptocurrency Forecasting and Sentiment Dashboard

**CoinSight** is an end-to-end predictive analytics system designed to forecast **Bitcoin (BTC)** price movements using a combination of **Deep Learning (LSTM)**, **Statistical Models (ARIMA, Prophet)**, and **Natural Language Processing (NLP)** for sentiment analysis.  

This project fulfills the requirements for a **Final-Year B.Tech Capstone Project** specializing in **Data Science / Computer Science**.

---

## 🌟 Features Implemented

This system integrates six major components into an interactive **Streamlit Dashboard**:

1. **📊 Cryptocurrency Data Collection**  
   - Automated extraction of historical **OHLCV** (Open, High, Low, Close, Volume) data via **`yfinance`**.

2. **🧹 Data Preprocessing**  
   - Cleaning, scaling with **`MinMaxScaler`**, and feature engineering (Daily Returns, Price Range).

3. **🧠 Time Series Forecasting Models**
   - **LSTM:** Captures non-linear, long-term sequential dependencies.  
   - **ARIMA:** Provides a robust statistical baseline.  
   - **Prophet:** Models trend, seasonality, and holidays for interpretable forecasts.

4. **💬 Volatility & Sentiment Analysis**
   - Uses **VADER (NLP)** to generate daily sentiment scores from simulated news/social media data.  
   - Sentiment is correlated with price movement to uncover behavioral patterns.

5. **📈 Graphical User Interface**
   - Fully interactive **Streamlit** dashboard for exploration, visualization, and insight delivery.

6. **🌍 Real-World Applications**
   - Provides **data-driven insights** into price targets, volatility, and market psychology.

---

## 🏗️ Project Architecture

The project follows a **modular and scalable architecture**, ensuring clean separation between data, modeling, and visualization.

```
cryptocurrency_tsa/
├── data/
│   ├── raw/
│   │   └── BTC-USD_historical_data.csv     # Raw historical price data
│   └── processed/
│       └── daily_sentiment.csv             # NLP-derived sentiment scores
├── models/
│   ├── lstm_model/                         # Trained Keras LSTM model files
│   ├── prophet_model.json                  # Serialized Prophet model
│   ├── arima_model.pkl                     # Trained Auto-ARIMA model
│   └── price_scaler.pkl                    # Scaler object for LSTM inverse transformation
├── src/
│   ├── data_handler.py                     # Data acquisition and preprocessing logic
│   ├── sentiment_analyzer.py               # NLP sentiment scoring logic (VADER)
│   └── model_trainer.py                    # Model training (ARIMA, LSTM, Prophet)
├── app.py                                  # Main Streamlit dashboard
└── requirements.txt                        # Python dependencies
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/CoinSight.git
cd CoinSight
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
.env\Scripts\activate        # On Windows
# source venv/bin/activate     # On macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> 💡 If the `requirements.txt` file is missing, you can use the dependency list provided in the documentation or generate one via:
> ```bash
> pip freeze > requirements.txt
> ```

### 4. Run Backend Pipeline (Data and Models)
Run the following scripts **sequentially** from the project root (`cryptocurrency_tsa/`):

```bash
python src/data_handler.py
python src/sentiment_analyzer.py
python src/model_trainer.py
```

### 5. Launch the Dashboard
Once preprocessing and training are complete, start the Streamlit app:

```bash
streamlit run app.py
```

Your default browser will open the **CoinSight Dashboard** at:
👉 [http://localhost:8501](http://localhost:8501)

---

## 📊 Example Insights

- **Forecast Visualization:** Compare LSTM, ARIMA, and Prophet predictions on a unified time series plot.  
- **Volatility Metrics:** Daily and weekly volatility estimation from returns data.  
- **Sentiment Correlation:** Interactive charts showing how positive/negative news impacts market behavior.

---

## 🧩 Tech Stack

| Category | Tools & Libraries |
|-----------|-------------------|
| **Data** | `pandas`, `numpy`, `yfinance` |
| **Modeling** | `Prophet`, `pmdarima`, `tensorflow.keras`, `scikit-learn` |
| **NLP & Sentiment** | `VADER`, `nltk` |
| **Visualization & App** | `matplotlib`, `plotly`, `streamlit` |
| **Utilities** | `joblib`, `json`, `os` |

---

## 👩‍💻 Developed By

**RENUKA SHARMA** 


---

## 📜 License

This project is released under the **MIT License**.  
You are free to use, modify, and distribute it with proper attribution.

---

### ⭐ If you found this project useful, please consider giving it a star on GitHub!
