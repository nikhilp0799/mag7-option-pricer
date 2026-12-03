"""Geometric Brownian Motion Monte Carlo pricer (future step).

Will simulate terminal prices under risk-neutral GBM,
S_T = S0 * exp((r - sigma^2 / 2) T + sigma sqrt(T) Z), and price European
calls/puts as discounted mean payoffs, with standard errors and a
Black-Scholes closed-form benchmark.
"""
