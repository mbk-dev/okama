# _Okama_ examples
Jupyter notebooks in this directory demonstrate the basic use of _okama_.

1. [howto](https://github.com/mbk-dev/okama/blob/master/examples/01%20howto.ipynb)
Main features of the _okama_ package: `Asset`, `AssetList`, and `Portfolio` objects.

2. [index funds performance](https://github.com/mbk-dev/okama/blob/master/examples/02%20index%20funds%20perfomance.ipynb)
Compare ETFs and mutual funds with their benchmarks. Review tracking difference, tracking error, beta, and correlation.

3. [investment portfolios](https://github.com/mbk-dev/okama/blob/master/examples/03%20investment%20portfolios.ipynb)
Learn about portfolio properties and compare multiple portfolios with each other.

4. [investment portfolios with DCF](https://github.com/mbk-dev/okama/blob/master/examples/04%20investment%20portfolios%20with%20DCF.ipynb)
Study portfolio strategies with cash flows, including withdrawals and contributions. Backtest the portfolio and forecast longevity with Monte Carlo simulation.
In *Financial planning without a portfolio*, compare three monthly withdrawal rules over 30 years on the same simulated paths. This standalone example uses `annual=True` in okama 4.2.0 or later.

5. [macroeconomics](https://github.com/mbk-dev/okama/blob/master/examples/05%20macroeconomics%20-%20inflation%20rates.ipynb)
Analyze historical inflation, key rates, and other macroeconomic indicators.

6. [efficient frontier single period](https://github.com/mbk-dev/okama/blob/master/examples/06%20efficient%20frontier%20single%20period.ipynb)
Use `EfficientFrontierSingle` for classic Markowitz frontiers where all portfolios are rebalanced monthly.

7. [efficient frontier multi-period](https://github.com/mbk-dev/okama/blob/master/examples/07%20efficient%20frontier%20multi-period.ipynb)
Explore multi-period optimization with custom rebalancing frequencies or portfolios without rebalancing.

8. [backtesting distribution](https://github.com/mbk-dev/okama/blob/master/examples/08%20backtesting%20distribution.ipynb)
Backtest portfolio return distributions with Jarque-Bera, Kolmogorov-Smirnov, and related diagnostics for normal, lognormal, and other probability distributions.

9. [financial database](https://github.com/mbk-dev/okama/blob/master/examples/09%20financial%20database.ipynb)
Query the okama database for stocks, ETFs, mutual funds, indexes, currencies, and macroeconomic data.

10. [forecasting](https://github.com/mbk-dev/okama/blob/master/examples/10%20forecasting.ipynb)
Forecast portfolio performance with normal, lognormal, Student's t, and historical distributions.
In *How wide is the range of ten-year outcomes?* compare monthly normal, lognormal and Student’s t returns using the same annual mean and volatility. This standalone example uses `annual=True` in okama 4.2.0 or later.

11. [rebalancing portfolio](https://github.com/mbk-dev/okama/blob/master/examples/11%20rebalancing%20portfolio.ipynb)
Compare calendar-based, threshold-based, and hybrid portfolio rebalancing strategies.

12. [active fund performance](https://github.com/mbk-dev/okama/blob/master/examples/12%20active%20fund%20performance.ipynb)
Estimate Jensen’s alpha with historical Treasury bill returns. Compare Value Trust, Magellan, Contrafund and Berkshire Hathaway across periods.

13. [custom assets](13%20custom%20assets.ipynb)
Import strategy returns, account for dividends and splits, and combine local holdings with ETFs in portfolios and efficient frontiers.

## Running the notebooks

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone the
repository, then run these commands from its root:

```bash
uv sync
uv run jupyter lab
```

Select the worktree's `.venv` Python interpreter in your editor. The default
contributor interpreter is Python 3.14; the notebooks also support Python 3.12
for Google Colab. Local installation cells leave the editable worktree package
in place. In Colab, those cells install the public package with `%pip` in the
current kernel; uv is not required there.

For automated execution, create a temporary kernel for this worktree instead of
using a kernel registered by another clone:

```bash
kernel_root=$(mktemp -d)
uv run python -m ipykernel install --prefix "$kernel_root" --name python3 --display-name "Python 3"
JUPYTER_PATH="$kernel_root/share/jupyter" uv run --no-sync pytest --nbmake --nbmake-kernel=python3 examples -q
```

The notebooks query the data API, so integration execution needs network access.
The temporary kernel directory can be removed after the tests finish. Existing
user kernels do not need to be replaced.
