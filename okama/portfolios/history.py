"""Portfolio history selection and reloading."""

from copy import copy, deepcopy
from typing import Self

from okama.api.request_scope import data_request_scope
from okama.asset_list import AssetList
from okama.common.make_asset_list import ListMaker
from okama.custom_asset import CustomAsset
from okama.portfolios.dcf import PortfolioDCF


class PortfolioHistory(ListMaker):
    """Select portfolio history from loaded returns or reload it for new inputs."""

    def _member_changed(self, member: ListMaker) -> None:
        self._reload_history(self._requested_first_date, self._requested_last_date, self.currency)

    def _reload_history(self, first_date: str | None, last_date: str | None, ccy: str) -> None:
        # Load before replacing state so failed requests leave the portfolio intact.
        history = AssetList(
            self._assets, first_date=first_date, last_date=last_date, ccy=ccy, inflation=hasattr(self, "inflation")
        )
        returns = history.assets_ror
        if returns.empty:
            raise ValueError("No common return observations in the selected date range.")
        returns = self._calculate_returns(returns)
        self.__dict__.update(vars(history))
        self.__dict__.pop("_dividend_padding", None)
        self._clear_cache()
        self.dcf.mc._clear_cf_cache()
        self._history_revision += 1
        self._ror = returns
        self.dcf.mc.ror = returns
        if hasattr(self, "inflation"):
            if self.dcf._discount_rate_input is None:
                self.dcf.discount_rate = None
            strategy = self.dcf.cashflow_parameters
            if hasattr(strategy, "_indexation_input") and strategy._indexation_input in (None, "inflation"):
                strategy.indexation = strategy._indexation_input

    @ListMaker.first_date.setter
    def first_date(self, value: str | None) -> None:
        self._reload_history(value, self._requested_last_date, self.currency)

    @ListMaker.last_date.setter
    def last_date(self, value: str | None) -> None:
        self._reload_history(self._requested_first_date, value, self.currency)

    @ListMaker.currency.setter
    def currency(self, value: str) -> None:
        self._reload_history(self._requested_first_date, self._requested_last_date, value)

    ccy = currency

    def with_inflation(self, inflation: bool) -> Self:
        """
        Return a portfolio with the requested inflation mode.

        The current instance is returned if its mode already matches. Otherwise
        the new portfolio reuses the loaded assets and currency-adjusted returns.
        Enabling inflation loads the inflation series and intersects both date
        ranges. Disabling it restores the requested nominal history without any
        downloads. Neither mode extends an asset beyond its last observation.

        Automatic indexation and discount rates follow the new history. An
        explicit numeric rate stays fixed. Explicit "inflation" indexation keeps
        its last resolved rate while inflation is off and resumes on reactivation.

        Examples
        --------
        >>> nominal = ok.Portfolio(["SPY.US", "BND.US"], inflation=False)
        >>> adjusted = nominal.with_inflation(True)
        >>> adjusted.get_cagr(real=True).tail()
        """
        if inflation == hasattr(self, "inflation"):
            return self

        custom = [item for item in self._assets if isinstance(item, CustomAsset)]
        if custom and inflation:
            self._check_custom_symbols(self._assets, custom, self.currency, inflation)
        self._sync_member_history()
        result = copy(self)
        # Keep asset objects (including nested portfolios), but isolate mutable containers.
        result._assets = self._assets.copy()
        result.asset_obj_dict = self.asset_obj_dict.copy()
        result.names = self.names.copy()
        result.local_names = self.local_names.copy()
        result.currencies = self.currencies.copy()
        result._assets_first_dates = self._assets_first_dates.copy()
        result._assets_last_dates = self._assets_last_dates.copy()
        result._nominal_assets_ror = self._nominal_assets_ror.copy()
        result.__dict__.pop("_dividend_padding", None)
        if not inflation:
            result._assets_first_dates.pop(self.inflation)
            result._assets_last_dates.pop(self.inflation)
            del result.inflation, result._inflation_instance, result.inflation_ts
            del result.inflation_first_date, result.inflation_last_date
        with data_request_scope():
            result._set_history_window(inflation, custom)

        # Setters clear DCF caches, so detach the original before using them.
        del result.dcf
        result.weights = copy(self.weights)
        result.rebalancing_strategy = copy(self.rebalancing_strategy)
        result._history_revision = 0
        result.dcf = PortfolioDCF(result, discount_rate=self.dcf._discount_rate_input)
        mc = self.dcf.mc
        result.dcf.set_mc_parameters(
            distribution=mc.distribution,
            distribution_parameters=copy(mc.distribution_parameters),
            period=mc.period,
            mc_number=mc.mc_number,
            seed=mc.seed,
        )
        strategy = self.dcf.cashflow_parameters
        if strategy is None:
            result.dcf.cashflow_parameters = None
        else:
            # Replace both parent and portfolio references without copying the asset graph.
            strategy = deepcopy(strategy, {id(strategy.parent): result})
            if hasattr(strategy, "_indexation_input") and (inflation or strategy._indexation_input is None):
                strategy.indexation = strategy._indexation_input
            result.dcf.cashflow_parameters = strategy
        return result
