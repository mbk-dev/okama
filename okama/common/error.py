from requests import HTTPError


class SymbolNotFoundError(HTTPError):
    """The data API returned HTTP 404 for a symbol metadata lookup."""

    symbol: str
    asset_symbol: str | None = None
    target_currency: str | None = None


class UndefinedIndexationError(ValueError):
    """The withdrawal strategy has no finite indexation rate."""


class NonFiniteReturnError(ValueError):
    """An asset has missing or infinite returns in the requested period."""


class IncompleteTotalReturnWarning(UserWarning):
    """The data API reports price-only returns for a distributing asset."""


class MissingDistributionsWarning(UserWarning):
    """A known income-paying fund has no distribution history in the data API."""


class ShortPeriodLengthError(Exception):
    """
    Raised when available period length is too short for the asset.
    """

    pass


class RollingWindowLengthBelowOneYearError(Exception):
    """
    Raised when rolling window size is below one year.
    """

    pass


class LongRollingWindowLengthError(Exception):
    """
    Raised when rolling window size is more than data history depth.
    """

    pass
