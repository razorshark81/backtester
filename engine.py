import pandas as pd
import numpy as np
from datetime import timedelta
from options_pricer import black_scholes

def run_options_backtest(
    df: pd.DataFrame, 
    initial_capital: float = 10000,
    option_type: str = 'call',
    dte: int = 30,
    strike_offset_pct: float = 0.0,
    risk_free_rate: float = 0.05
):
    """
    Simulates an options strategy:
    e.g. Always holding a DTE days to expiration call/put, rolling it when it expires.
    """
    df = df.copy()
    
    cash = initial_capital
    equity_curve = []
    
    current_position = None  # Dict to store option details
    
    # Pre-calculate dates for easier access
    df['Date'] = df.index
    
    for i in range(len(df)):
        row = df.iloc[i]
        date = row['Date']
        S = row['Close']
        sigma = row['HistVol']
        
        # If we have a position, evaluate it
        if current_position is not None:
            # Check if it's expired
            if date >= current_position['expiration_date']:
                # Settle option
                if option_type == 'call':
                    payoff = max(0, S - current_position['strike'])
                else:
                    payoff = max(0, current_position['strike'] - S)
                
                # Add proceeds to cash
                cash += payoff * current_position['quantity'] * 100 # options multiplier is 100
                current_position = None
            else:
                # Mark to market
                T = (current_position['expiration_date'] - date).days / 365.0
                if T > 0:
                    current_price = black_scholes(S, current_position['strike'], T, risk_free_rate, sigma, option_type)
                else:
                    if option_type == 'call':
                        current_price = max(0, S - current_position['strike'])
                    else:
                        current_price = max(0, current_position['strike'] - S)
                
                current_position['current_price'] = current_price
        
        # If no position, enter a new one
        if current_position is None and i < len(df) - 1:
            # We buy an option
            K = S * (1 + strike_offset_pct)
            expiration_date = date + timedelta(days=dte)
            T = dte / 365.0
            
            # Calculate option premium using Black-Scholes
            option_price = black_scholes(S, K, T, risk_free_rate, sigma, option_type)
            
            if option_price > 0 and cash > (option_price * 100):
                # Calculate how many contracts we can buy (let's say we bet 10% of portfolio)
                risk_amount = cash * 0.10
                quantity = int(risk_amount / (option_price * 100))
                
                if quantity > 0:
                    cost = quantity * option_price * 100
                    cash -= cost
                    current_position = {
                        'strike': K,
                        'expiration_date': expiration_date,
                        'quantity': quantity,
                        'entry_price': option_price,
                        'current_price': option_price
                    }
        
        # Calculate daily equity
        if current_position is not None:
            option_value = current_position['current_price'] * current_position['quantity'] * 100
            total_equity = cash + option_value
        else:
            total_equity = cash
            
        equity_curve.append({
            'Date': date,
            'Equity': total_equity
        })
        
    equity_df = pd.DataFrame(equity_curve)
    equity_df.set_index('Date', inplace=True)
    
    # Calculate Drawdown
    equity_df['Peak'] = equity_df['Equity'].cummax()
    equity_df['Drawdown'] = (equity_df['Equity'] - equity_df['Peak']) / equity_df['Peak']
    
    return equity_df
