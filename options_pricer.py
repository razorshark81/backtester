import numpy as np
from scipy.stats import norm

def black_scholes(S, K, T, r, sigma, option_type='call'):
    """
    Simulate option pricing using Black-Scholes formula.
    
    Parameters:
    S : float - Current stock price
    K : float - Strike price
    T : float - Time to expiration in years (e.g. 30/365)
    r : float - Risk-free interest rate (e.g. 0.05 for 5%)
    sigma : float - Volatility of the stock (e.g. 0.20 for 20%)
    option_type : str - 'call' or 'put'
    
    Returns:
    float - Theoretical option price
    """
    if T <= 0:
        # At expiration, payoff is intrinsic value
        if option_type.lower() == 'call':
            return max(0.0, S - K)
        else:
            return max(0.0, K - S)
            
    # Add a tiny amount to sigma to prevent division by zero if vol is exactly 0
    sigma = max(sigma, 1e-6)
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type.lower() == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type.lower() == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
        
    return price

def calculate_option_greeks(S, K, T, r, sigma, option_type='call'):
    """
    Calculate Greeks (Delta, Gamma, Theta, Vega)
    """
    if T <= 0:
        return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}
        
    sigma = max(sigma, 1e-6)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    # Delta
    if option_type.lower() == 'call':
        delta = norm.cdf(d1)
    else:
        delta = norm.cdf(d1) - 1
        
    # Gamma (same for call and put)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    
    # Vega (same for call and put), usually expressed per 1% change
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    
    # Theta (usually expressed per 1 day change)
    if option_type.lower() == 'call':
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
                 
    return {
        'delta': delta,
        'gamma': gamma,
        'theta': theta,
        'vega': vega
    }
