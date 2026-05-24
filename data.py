import os
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

CACHE_DIR = "cache"

def get_historical_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches historical OHLCV data using yfinance.
    Caches data locally to avoid redundant network calls and quota limits.
    """
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)
        
    cache_file = os.path.join(CACHE_DIR, f"{ticker}_daily.csv")
    
    # Try to load from cache
    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        # Check if we need to update the cache
        # Simplest approach for this tool: if the requested end_date is newer than max date in cache, re-fetch.
        max_date = df.index.max()
        requested_end = pd.to_datetime(end_date)
        if requested_end <= max_date + pd.Timedelta(days=1):
            # Cache hit, just slice it
            # Ensure the timezone matches (yfinance sometimes returns timezone-aware)
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            mask = (df.index >= pd.to_datetime(start_date)) & (df.index <= pd.to_datetime(end_date))
            return df.loc[mask]

    # Cache miss or need update
    print(f"Fetching data for {ticker} from yfinance...")
    stock = yf.Ticker(ticker)
    # Get max data available to build a robust cache
    df = stock.history(period="max")
    
    if df.empty:
        raise ValueError(f"No data found for ticker {ticker}")
        
    # Standardize timezone
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
        
    # Calculate historical volatility (20-day annualized) - useful for options pricing
    df['Returns'] = df['Close'].pct_change()
    df['HistVol'] = df['Returns'].rolling(window=20).std() * (252 ** 0.5)
    # Forward fill NaN vols with something reasonable or backfill
    df['HistVol'] = df['HistVol'].bfill()
    
    # Calculate some basic indicators for stock strategies
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    # Save to cache
    df.to_csv(cache_file)
    
    # Slice to requested dates
    mask = (df.index >= pd.to_datetime(start_date)) & (df.index <= pd.to_datetime(end_date))
    return df.loc[mask]
