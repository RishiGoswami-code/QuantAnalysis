import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

stockdata = yf.download("AAPL", start = "2020-01-01")

# plt.plot(stockdata.index, stockdata["Close"])

from statsmodels.tsa.seasonal import seasonal_decompose

# seasonalResult = seasonal_decompose(stockdata["Close"], model="multiplicative", period=365)

# seasonalResult.plot()

returns = np.log(stockdata["Close"]/(stockdata["Close"].shift(1).dropna()))
# print(returns.head())

# stockdata["Close"].plot(title="Stockdata Multiplicative")
# returns.plot(title="Stockdata with Additive Property")
# plt.show()


'''
DECOMPOSITION TO SEE THE TREND AND SEASONALITY AND RESIDUE
'''

from statsmodels.tsa.seasonal import seasonal_decompose
import numpy as np
import matplotlib.pyplot as plt

# Prices
mul_decomposition = seasonal_decompose(
    stockdata["Close"],
    model="multiplicative",
    period=365
)

add_decomposition = seasonal_decompose(
    stockdata["Close"],
    model="additive",
    period=365
)

# Log prices (THIS replaces return decomposition)
log_price = np.log(stockdata["Close"])

log_price_decomposition = seasonal_decompose(
    log_price,
    model="additive",
    period=365
)

# Plot correctly
fig = mul_decomposition.plot()
fig.suptitle("Multiplicative Decomposition on Stock Prices")
plt.show()

fig = add_decomposition.plot()
fig.suptitle("Additive Decomposition on Stock Prices (Weak Model)")
plt.show()

fig = log_price_decomposition.plot()
fig.suptitle("Additive Decomposition on Log Prices (Correct)")
plt.show()
