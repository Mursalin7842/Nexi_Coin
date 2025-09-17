# 🪙 Nexi Coin Risk Prediction

An AI-powered cryptocurrency risk assessment tool that uses machine learning to predict potential price drops using real-time market data from Binance.

## 🌟 Features

- **Machine Learning Prediction**: XGBoost model trained on historical cryptocurrency data.
- **Real-time Data**: Fetches live market data from Binance API.
- **Technical Analysis**: 25+ technical indicators including RSI, MACD, Bollinger Bands, ADX.
- **Risk Classification**: Provides HIGH/MEDIUM/LOW risk levels with probability scores.
- **Web Interface**: Beautiful, responsive HTML interface for easy interaction.
- **REST API**: Complete Flask API for integration with other applications.

## 📊 Model Details

- **Model Type**: XGBoost Binary Classifier
- **Prediction Target**: 8% price drop within 7 days
- **Features**: 25 technical and market indicators
- **Training Data**: Historical cryptocurrency data with comprehensive feature engineering

### Technical Indicators Used:
- **Price Features**: OHLCV, returns, log returns
- **Moving Averages**: 7, 30, 90-day periods
- **Volatility**: 7-day and 30-day rolling volatility
- **Technical Indicators**: RSI (14), MACD, Bollinger Bands, ADX
- **Volume Features**: Volume change, trades per volume ratio

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Mursalin7842/Nexi_Coin.git
   cd Nexi_Coin
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # or
   source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. **Start the Flask API**
   ```bash
   cd backend
   python app.py
   ```
   The API will be available at `http://127.0.0.1:5000`

2. **Start the web interface** (in a new terminal)
   ```bash
   python -m http.server 8000
   ```
   Open your browser to `http://127.0.0.1:8000`

## 🖥️ Usage

### Web Interface
1. Open the web interface at `http://127.0.0.1:8000`
2. Enter a cryptocurrency symbol (e.g., `BTCUSDT`, `bitcoin`, `ethereum`)
3. Select the number of historical days to analyze
4. Click "Predict Risk" to get AI-powered risk assessment

### API Endpoints

#### Get Risk Prediction
```http
GET /predict/{symbol}?days=90
```

**Example:**
```bash
curl "http://127.0.0.1:5000/predict/BTCUSDT?days=90"
```

**Response:**
```json
{
  "symbol": "BTCUSDT",
  "risk_assessment": {
    "level": "LOW",
    "probability": 0.066,
    "description": "Low risk of significant price drop in next 7 days",
    "confidence": "high"
  },
  "market_data": {
    "current_price": 65420.50,
    "price_change_24h": 2.15,
    "volume_24h": 1240000000
  },
  "technical_indicators": {
    "rsi_14": 45.2,
    "volatility_7d": 0.024,
    "ma_7": 64800.30,
    "ma_30": 63200.10
  },
  "model_info": {
    "prediction_horizon": "7 days",
    "risk_threshold": "8% drop",
    "data_points_used": 90
  }
}
```

#### Other Endpoints
- `GET /health` - API health check
- `GET /supported-coins` - List of supported cryptocurrency symbols
- `GET /model-info` - Information about the ML model
- `GET /` - API documentation

## 📁 Project Structure

```
Nexi_Coin/
├── backend/
│   ├── app.py                          # Flask API application
│   ├── helpers.py                      # Data fetching and feature calculation
│   ├── general_risk_model_v2.joblib    # Trained XGBoost model
│   └── general_risk_model_v2.meta.json # Model metadata
├── notebooks/
│   ├── 1_Data_Exploration_and_Training.ipynb  # Model training notebook
│   └── [data files and training scripts]
├── index.html                          # Web interface
├── requirements.txt                    # Python dependencies
├── .gitignore                         # Git ignore rules
└── README.md                          # This file
```

## 🔧 Technical Details

### Risk Levels
- **HIGH RISK** (≥60% probability): High likelihood of 8%+ price drop within 7 days
- **MEDIUM RISK** (35-60% probability): Moderate risk of price decline
- **LOW RISK** (<35% probability): Low likelihood of significant price drop

### Supported Cryptocurrencies
The API supports major cryptocurrencies including:
- Bitcoin (BTCUSDT, bitcoin)
- Ethereum (ETHUSDT, ethereum)
- Binance Coin (BNBUSDT, binancecoin)
- Cardano (ADAUSDT, cardano)
- Solana (SOLUSDT, solana)
- And many more...

### Data Source
- **Primary**: Binance Public API
- **Data Type**: OHLCV (Open, High, Low, Close, Volume) + Trade count
- **Update Frequency**: Real-time market data
- **Historical Range**: Up to 365 days

## 🛠️ Development

### Model Training
The model was trained using the Jupyter notebook in the `notebooks/` folder. The training process includes:

1. **Data Collection**: Historical cryptocurrency data from multiple sources
2. **Feature Engineering**: Calculation of 25+ technical indicators
3. **Target Creation**: Binary classification for 8% drops within 7 days
4. **Model Training**: XGBoost with hyperparameter optimization
5. **Evaluation**: Comprehensive testing on unseen data

### Adding New Features
To add new technical indicators:

1. Update the `compute_features()` function in `helpers.py`
2. Retrain the model with the new features
3. Update the feature list in model metadata

## 📝 License

This project is for educational and research purposes.

## ⚠️ Disclaimer

**This tool is for educational and informational purposes only. Cryptocurrency investments are highly speculative and carry significant risks. Past performance does not guarantee future results. Always conduct your own research and consider consulting with financial advisors before making investment decisions.**

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## 📞 Support

If you encounter any issues or have questions, please open an issue on GitHub.

---

**Made with ❤️ for the crypto community**
