"""Parameter estimation (future step).

Will turn a price history into model inputs: daily log returns, annualised
drift and volatility for GBM, the spot price S0, the strike K (from the
selected window or the full history), time to maturity T, and the risk-free
rate r from ``src.data.get_risk_free_rate``.
"""
