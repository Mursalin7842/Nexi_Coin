"""
Nexi Coin Risk Prediction API

Flask application that provides cryptocurrency risk assessment using
a trained XGBoost model with technical indicators and market features.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

from helpers import (
    get_live_data,
    compute_features,
    prepare_prediction_features,
    classify_risk,
    validate_symbol,
    get_supported_coins,
    health_check
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app, origins=["http://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:3000", "http://localhost:3000"])

# Global variables for model and metadata
model = None
model_metadata = None

# Configuration
MODEL_PATH = Path(__file__).parent / "general_risk_model_v2.joblib"
METADATA_PATH = Path(__file__).parent / "general_risk_model_v2.meta.json"


def load_model() -> bool:
    """
    Load the trained model and its metadata.
    
    Returns:
        True if successful, False otherwise
    """
    global model, model_metadata
    
    try:
        # Load the model
        if not MODEL_PATH.exists():
            logger.error(f"Model file not found: {MODEL_PATH}")
            return False
        
        model = joblib.load(MODEL_PATH)
        logger.info(f"Model loaded successfully from {MODEL_PATH}")
        
        # Load metadata
        if METADATA_PATH.exists():
            with open(METADATA_PATH, 'r') as f:
                model_metadata = json.load(f)
            logger.info(f"Model metadata loaded: {len(model_metadata.get('features', []))} features")
        else:
            logger.warning(f"Metadata file not found: {METADATA_PATH}")
            # Fallback metadata based on training notebook analysis
            model_metadata = {
                "features": [
                    "open", "high", "low", "close", "volume", "trades", 
                    "return_1d", "log_return", "volume_change", 
                    "volatility_7d", "volatility_30d", 
                    "ma_7", "ma_30", "ma_90", 
                    "RSI_14", "MACD_12_26_9", "MACDs_12_26_9", "MACDh_12_26_9",
                    "BBL_20_2.0", "BBM_20_2.0", "BBU_20_2.0", "BBP_20_2.0", "BBB_20_2.0",
                    "ADX_14", "trades_per_volume"
                ],
                "drop_pct": 0.08,
                "future_days": 7
            }
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    try:
        # Check if model is loaded
        model_status = "loaded" if model is not None else "not_loaded"
        
        # Check helper functions
        helper_status = health_check()
        
        # Overall status
        status = "healthy" if model_status == "loaded" and helper_status["status"] == "healthy" else "degraded"
        
        return jsonify({
            "status": status,
            "model": model_status,
            "helpers": helper_status,
            "features_count": len(model_metadata.get("features", [])) if model_metadata else 0
        })
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/predict/<symbol>', methods=['GET'])
def predict_risk(symbol: str):
    """
    Predict risk for a specific cryptocurrency.
    
    Args:
        symbol: Binance trading pair symbol (e.g., 'BTCUSDT', 'BTC', 'bitcoin')
    
    Query Parameters:
        days: Number of days of historical data to use (default: 90)
    
    Returns:
        JSON response with risk prediction
    """
    try:
        # Validate inputs
        if model is None:
            return jsonify({"error": "Model not loaded"}), 503
        
        symbol = validate_symbol(symbol)
        days = int(request.args.get('days', 90))
        
        if days < 30 or days > 365:
            return jsonify({"error": "Days parameter must be between 30 and 365"}), 400
        
        logger.info(f"Predicting risk for {symbol} using {days} days of data")
        
        # Fetch live data
        try:
            df = get_live_data(symbol, days)
        except Exception as e:
            logger.error(f"Data fetch failed for {symbol}: {e}")
            return jsonify({
                "error": "Failed to fetch market data",
                "details": str(e),
                "symbol": symbol
            }), 503
        
        if len(df) < 30:
            return jsonify({
                "error": "Insufficient data for prediction",
                "details": f"Need at least 30 days, got {len(df)}",
                "symbol": symbol
            }), 400
        
        # Compute features
        try:
            df_with_features = compute_features(df)
        except Exception as e:
            logger.error(f"Feature computation failed for {symbol}: {e}")
            return jsonify({
                "error": "Failed to compute features",
                "details": str(e),
                "symbol": symbol
            }), 500
        
        # Prepare features for prediction
        try:
            if model_metadata is None:
                return jsonify({"error": "Model metadata not available"}), 503
            
            feature_names = model_metadata["features"]
            X = prepare_prediction_features(df_with_features, feature_names)
            
            # Make prediction
            probability = model.predict_proba(X)[0, 1]  # Probability of class 1 (risk)
            risk_level, description = classify_risk(probability)
            
        except Exception as e:
            logger.error(f"Prediction failed for {symbol}: {e}")
            return jsonify({
                "error": "Prediction failed",
                "details": str(e),
                "symbol": symbol
            }), 500
        
        # Get current price info
        latest_data = df_with_features.iloc[-1]
        
        # Prepare response
        response = {
            "symbol": symbol,
            "risk_assessment": {
                "level": risk_level,
                "probability": float(probability),
                "description": description,
                "confidence": "high" if abs(probability - 0.5) > 0.3 else "medium"
            },
            "market_data": {
                "current_price": float(latest_data['close']),
                "price_change_24h": float(latest_data['return_1d'] * 100) if not pd.isna(latest_data['return_1d']) else None,
                "volume_24h": float(latest_data['volume']),
                "data_date": latest_data['date'].isoformat() if 'date' in latest_data else None
            },
            "technical_indicators": {
                "rsi_14": float(latest_data['RSI_14']) if not pd.isna(latest_data['RSI_14']) else None,
                "volatility_7d": float(latest_data['volatility_7d']) if not pd.isna(latest_data['volatility_7d']) else None,
                "ma_7": float(latest_data['ma_7']) if not pd.isna(latest_data['ma_7']) else None,
                "ma_30": float(latest_data['ma_30']) if not pd.isna(latest_data['ma_30']) else None
            },
            "model_info": {
                "prediction_horizon": f"{model_metadata['future_days']} days" if model_metadata else "7 days",
                "risk_threshold": f"{model_metadata['drop_pct'] * 100}% drop" if model_metadata else "8% drop",
                "data_points_used": len(df_with_features)
            },
            "timestamp": pd.Timestamp.now().isoformat()
        }
        
        logger.info(f"Prediction completed for {symbol}: {risk_level} ({probability:.3f})")
        return jsonify(response)
        
    except ValueError as e:
        return jsonify({"error": "Invalid input", "details": str(e)}), 400
    except Exception as e:
        logger.error(f"Unexpected error in prediction for {symbol}: {e}")
        return jsonify({"error": "Internal server error", "details": str(e)}), 500


@app.route('/supported-coins', methods=['GET'])
def supported_coins():
    """Get list of supported cryptocurrency symbols."""
    return jsonify({
        "supported_symbols": get_supported_coins(),
        "total_count": len(get_supported_coins()),
        "note": "These are popular trading pairs available on Binance (USDT pairs)"
    })


@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model."""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503
    
    if model_metadata is None:
        return jsonify({"error": "Model metadata not available"}), 503
    
    return jsonify({
        "model_type": "XGBoost Binary Classifier",
        "features": model_metadata["features"],
        "feature_count": len(model_metadata["features"]),
        "prediction_target": f"Price drop >= {model_metadata['drop_pct'] * 100}% within {model_metadata['future_days']} days",
        "training_info": {
            "drop_threshold": model_metadata["drop_pct"],
            "future_days": model_metadata["future_days"]
        },
        "risk_levels": {
            "HIGH": "Probability >= 0.6",
            "MEDIUM": "Probability 0.35-0.6",
            "LOW": "Probability < 0.35"
        }
    })


@app.route('/', methods=['GET'])
def index():
    """API documentation endpoint."""
    return jsonify({
        "name": "Nexi Coin Risk Prediction API",
        "version": "2.0",
        "description": "Cryptocurrency risk assessment using machine learning with Binance data",
        "endpoints": {
            "GET /health": "Health check",
            "GET /predict/<symbol>": "Risk prediction for specific trading pair",
            "GET /supported-coins": "List of supported cryptocurrency symbols",
            "GET /model-info": "Information about the ML model",
            "GET /": "This documentation"
        },
        "example_usage": {
            "predict_bitcoin": "/predict/BTCUSDT",
            "predict_ethereum": "/predict/ETHUSDT?days=60",
            "predict_by_name": "/predict/bitcoin",
            "health_check": "/health"
        },
        "note": "Use Binance symbols (e.g., 'BTCUSDT', 'ETHUSDT') or common names (e.g., 'bitcoin', 'ethereum')"
    })


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        "error": "Endpoint not found",
        "message": "Please check the API documentation at the root endpoint (/)"
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {error}")
    return jsonify({
        "error": "Internal server error",
        "message": "An unexpected error occurred"
    }), 500


def create_app():
    """Application factory."""
    # Load model on startup
    if not load_model():
        logger.error("Failed to load model on startup")
        # You might want to exit here or handle this differently
    
    return app


if __name__ == '__main__':
    # Load model
    if not load_model():
        logger.error("Failed to load model. Exiting.")
        exit(1)
    
    # Get configuration from environment
    host = os.environ.get('FLASK_HOST', '127.0.0.1')
    port = int(os.environ.get('FLASK_PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Nexi Coin Risk Prediction API on {host}:{port}")
    app.run(host=host, port=port, debug=debug)
