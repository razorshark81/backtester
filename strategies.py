import pandas as pd
import numpy as np

def run_sma_crossover_stock(df: pd.DataFrame, initial_capital: float = 10000):
    """
    Simple stock strategy: Buy when SMA50 > SMA200, Sell otherwise.
    """
    df = df.copy()
    
    # Generate signals
    df['Signal'] = 0
    # Condition for long
    df.loc[df['SMA_50'] > df['SMA_200'], 'Signal'] = 1
    
    # Calculate daily returns
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Strategy returns (shift signal by 1 day to simulate buying at next day's open/close)
    df['Strategy_Return'] = df['Signal'].shift(1) * df['Daily_Return']
    
    # Calculate Equity
    df['Strategy_Return'] = df['Strategy_Return'].fillna(0)
    df['Equity'] = initial_capital * (1 + df['Strategy_Return']).cumprod()
    
    # Calculate Drawdown
    df['Peak'] = df['Equity'].cummax()
    df['Drawdown'] = (df['Equity'] - df['Peak']) / df['Peak']
    
    return df

def run_buy_and_hold_stock(df: pd.DataFrame, initial_capital: float = 10000):
    """
    Benchmark strategy.
    """
    df = df.copy()
    df['Daily_Return'] = df['Close'].pct_change().fillna(0)
    df['Equity'] = initial_capital * (1 + df['Daily_Return']).cumprod()
    df['Peak'] = df['Equity'].cummax()
    df['Drawdown'] = (df['Equity'] - df['Peak']) / df['Peak']
    return df
