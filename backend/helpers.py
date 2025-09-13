"""
Helper functions for Nexi Coin risk prediction model.
This module contains functions to fetch live cryptocurrency data and compute
the same features used in model training.
"""

import pandas as pd
import numpy as np
import requests
import logging
from typing import Dict, List, Optional, Tuple, Any
from ta.momentum import RSIIndicator
from ta.trend import MACD, ADXIndicator
from ta.volatility import BollingerBands

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_live_data(symbol: str, days: int = 90) -> pd.DataFrame:
    """
    Fetch live cryptocurrency data from Binance API.
    
    Args:
        symbol: Binance trading pair symbol (e.g., 'BTCUSDT', 'ETHUSDT')
        days: Number of days of historical data to fetch (default: 90)
    
    Returns:
        DataFrame with columns: date, open, high, low, close, volume, trades
    """
    symbol = normalize_binance_symbol(symbol)
    
    url = "https://api.binance.com/api/v3/klines"
    limit = min(days, 1000)
    
    params = {
        "symbol": symbol,
        "interval": "1d",
        "limit": limit
    }
    
    headers = {
        "User-Agent": "NexiCoin/1.0 (Risk Assessment API)"
    }
    
    try:
        logger.info(f"Fetching data for {symbol} from Binance...")
        response = requests.get(url, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        
        data = response.json()
        
        if not data or not isinstance(data, list):
            raise ValueError(f"Invalid data format received for {symbol}")
        
        # Convert to DataFrame
        df = pd.DataFrame(data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume', 
            'close_time', 'quote_volume', 'trades', 'taker_buy_volume', 
            'taker_buy_quote_volume', 'ignore'
        ])
        
        df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df[['date', 'open', 'high', 'low', 'close', 'volume', 'trades']].copy()
        
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'trades']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.sort_values('date').reset_index(drop=True)
        
        logger.info(f"Successfully fetched {len(df)} days of data for {symbol}")
        return df
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Network error fetching data for {symbol}: {e}")
        raise
    except Exception as e:
        logger.error(f"Error processing data for {symbol}: {e}")
        raise


def normalize_binance_symbol(symbol: str) -> str:
    """
    Normalize a cryptocurrency symbol for Binance API.
    
    Args:
        symbol: Raw symbol (e.g., 'BTC', 'bitcoin', 'BTCUSDT')
    
    Returns:
        Normalized Binance symbol (e.g., 'BTCUSDT')
    """
    # Convert to uppercase and remove spaces
    symbol = symbol.upper().strip()
    
    # Common coin name to symbol mapping
    name_to_symbol = {
        'BITCOIN': 'BTC',
        'ETHEREUM': 'ETH',
        'BINANCECOIN': 'BNB',
        'CARDANO': 'ADA',
        'SOLANA': 'SOL',
        'XRP': 'XRP',
        'POLKADOT': 'DOT',
        'DOGECOIN': 'DOGE',
        'AVALANCHE': 'AVAX',
        'CHAINLINK': 'LINK',
        'POLYGON': 'MATIC',
        'LITECOIN': 'LTC',
        'BITCOINCASH': 'BCH',
        'UNISWAP': 'UNI',
        'COSMOS': 'ATOM',
        'ALGORAND': 'ALGO',
        'FILECOIN': 'FIL',
        'VECHAIN': 'VET',
        'TRON': 'TRX',
        'ETHEREUMCLASSIC': 'ETC'
    }
    
    # If it's a full name, convert to symbol
    if symbol in name_to_symbol:
        symbol = name_to_symbol[symbol]
    
    # If it already ends with USDT, return as is
    if symbol.endswith('USDT'):
        return symbol
    
    # If it ends with USD, replace with USDT
    if symbol.endswith('USD'):
        return symbol[:-3] + 'USDT'
    
    # Otherwise, append USDT
    return symbol + 'USDT'


def get_binance_exchange_info() -> Dict[str, Any]:
    """
    Get exchange information from Binance to validate symbols.
    
    Returns:
        Dictionary with exchange information
    """
    try:
        url = "https://api.binance.com/api/v3/exchangeInfo"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.warning(f"Could not fetch Binance exchange info: {e}")
        return {}


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all features used in the risk prediction model.
    This function replicates the exact feature engineering from the training notebook.
    
    Args:
        df: DataFrame with OHLCV data
    
    Returns:
        DataFrame with computed features
    """
    data = df.copy()
    data = data.sort_values('date').reset_index(drop=True)
    
    data['close_prev'] = data['close'].shift(1)
    data['return_1d'] = data['close'].pct_change()
    data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    data['volume_change'] = data['volume'].pct_change()
    
    data['volatility_30d'] = data['log_return'].rolling(window=30, min_periods=10).std()
    data['volatility_7d'] = data['log_return'].rolling(window=7, min_periods=5).std()
    
    data['ma_7'] = data['close'].rolling(window=7, min_periods=3).mean()
    data['ma_30'] = data['close'].rolling(window=30, min_periods=10).mean()
    data['ma_90'] = data['close'].rolling(window=90, min_periods=30).mean()
    
    # Technical indicators with error handling
    try:
        rsi = RSIIndicator(close=data['close'], window=14)
        data['RSI_14'] = rsi.rsi()
    except Exception as e:
        logger.warning(f"RSI calculation failed: {e}")
        data['RSI_14'] = np.nan
    
    try:
        macd = MACD(close=data['close'], window_slow=26, window_fast=12, window_sign=9)
        data['MACD_12_26_9'] = macd.macd()
        data['MACDs_12_26_9'] = macd.macd_signal()
        data['MACDh_12_26_9'] = macd.macd_diff()
    except Exception as e:
        logger.warning(f"MACD calculation failed: {e}")
        data['MACD_12_26_9'] = np.nan
        data['MACDs_12_26_9'] = np.nan
        data['MACDh_12_26_9'] = np.nan
    
    try:
        bb = BollingerBands(close=data['close'], window=20, window_dev=2)
        data['BBL_20_2.0'] = bb.bollinger_lband()
        data['BBM_20_2.0'] = bb.bollinger_mavg()
        data['BBU_20_2.0'] = bb.bollinger_hband()
        data['BBP_20_2.0'] = bb.bollinger_pband()
        data['BBB_20_2.0'] = (data['BBU_20_2.0'] - data['BBL_20_2.0']) / (data['BBM_20_2.0'] + 1e-9)
    except Exception as e:
        logger.warning(f"Bollinger Bands calculation failed: {e}")
        data['BBL_20_2.0'] = np.nan
        data['BBM_20_2.0'] = np.nan
        data['BBU_20_2.0'] = np.nan
        data['BBP_20_2.0'] = np.nan
        data['BBB_20_2.0'] = np.nan
    
    try:
        adx = ADXIndicator(high=data['high'], low=data['low'], close=data['close'], window=14)
        data['ADX_14'] = adx.adx()
    except Exception as e:
        logger.warning(f"ADX calculation failed: {e}")
        data['ADX_14'] = np.nan
    
    # Liquidity proxy
    data['trades_per_volume'] = data['trades'] / (data['volume'] + 1e-9)
    
    return data


def prepare_prediction_features(df: pd.DataFrame, feature_names: List[str]) -> np.ndarray:
    """
    Prepare features for model prediction by selecting the required columns
    and handling missing values.
    
    Args:
        df: DataFrame with computed features
        feature_names: List of feature names expected by the model
    
    Returns:
        NumPy array ready for model prediction
    """
    # Get the latest (most recent) row for prediction
    latest_data = df.iloc[-1:].copy()
    
    # Select only the features used by the model
    feature_data = latest_data[feature_names]
    
    # Fill NaN values with 0 (same as training)
    feature_data = feature_data.fillna(0)
    
    return feature_data.values


def classify_risk(probability: float) -> Tuple[str, str]:
    """
    Convert model probability to risk classification.
    
    Args:
        probability: Model probability output (0-1)
    
    Returns:
        Tuple of (risk_level, description)
    """
    if probability >= 0.6:
        return "HIGH", "High risk of significant price drop (>8%) in next 7 days"
    elif probability >= 0.35:
        return "MEDIUM", "Moderate risk of price decline in next 7 days"
    else:
        return "LOW", "Low risk of significant price drop in next 7 days"


def validate_symbol(symbol: str) -> str:
    """
    Validate and normalize symbol for Binance API.
    
    Args:
        symbol: Raw symbol identifier
    
    Returns:
        Normalized Binance symbol
    
    Raises:
        ValueError: If symbol is invalid
    """
    if not symbol or not isinstance(symbol, str):
        raise ValueError("Symbol must be a non-empty string")
    
    # Normalize the symbol
    normalized = normalize_binance_symbol(symbol)
    
    # Basic validation
    if len(normalized) < 6 or len(normalized) > 12:
        raise ValueError("Symbol must be between 6 and 12 characters after normalization")
    
    # Must end with USDT for our API
    if not normalized.endswith('USDT'):
        raise ValueError("Symbol must be a USDT trading pair")
    
    return normalized


def get_supported_coins() -> List[str]:
    """
    Get a list of popular supported cryptocurrency symbols for Binance.
    
    Returns:
        List of supported Binance symbols
    """
    return [
        'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'ADAUSDT', 'SOLUSDT',
        'XRPUSDT', 'DOTUSDT', 'DOGEUSDT', 'AVAXUSDT', 'LINKUSDT',
        'MATICUSDT', 'LTCUSDT', 'BCHUSDT', 'UNIUSDT', 'ATOMUSDT',
        'ALGOUSDT', 'FILUSDT', 'VETUSDT', 'TRXUSDT', 'ETCUSDT'
    ]


def health_check() -> Dict[str, str]:
    """
    Perform a basic health check of the helper functions.
    
    Returns:
        Dictionary with health status
    """
    try:
        # Test a simple API call to Binance
        test_data = get_live_data('BTCUSDT', days=7)
        if len(test_data) > 0:
            return {"status": "healthy", "message": "Binance API endpoints accessible"}
        else:
            return {"status": "warning", "message": "Binance API accessible but no data returned"}
    except Exception as e:
        return {"status": "error", "message": f"Health check failed: {str(e)}"}
