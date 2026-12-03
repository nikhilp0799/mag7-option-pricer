"""Two-component normal mixture Monte Carlo pricer (future step).

Will fit a two-component Gaussian mixture (scikit-learn GaussianMixture) to
historical log returns, re-centre it to the risk-neutral drift, sample
terminal prices from the mixture, and price European calls/puts.
"""
