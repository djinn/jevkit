"""Currency-aware quantities for deterministic calculation.

Money is a ``Decimal`` plus a currency code. Two rules matter for an engine that
decides claims:

* arithmetic on money is exact (binary floats are not - 0.1 + 0.2 is not 0.3);
* adding two different currencies is an error, not a silent sum, because the
  correct answer needs a rate and a date and the engine has neither.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


class CurrencyMismatchError(ValueError):
    """Raised when money from two currencies is combined."""


@dataclass(frozen=True, slots=True)
class Money:
    amount: Decimal
    currency: str = "AUD"

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _to_decimal(self.amount))
        object.__setattr__(self, "currency", self.currency.upper())

    # -- arithmetic ------------------------------------------------------
    def __add__(self, other: Any) -> Money:
        if isinstance(other, Money):
            self._require_same_currency(other)
            return Money(self.amount + other.amount, self.currency)
        return Money(self.amount + _to_decimal(other), self.currency)

    def __sub__(self, other: Any) -> Money:
        if isinstance(other, Money):
            self._require_same_currency(other)
            return Money(self.amount - other.amount, self.currency)
        return Money(self.amount - _to_decimal(other), self.currency)

    def __mul__(self, other: Any) -> Money:
        if isinstance(other, Money):
            raise TypeError("multiplying money by money has no currency meaning")
        return Money(self.amount * _to_decimal(other), self.currency)

    def __truediv__(self, other: Any) -> Any:
        if isinstance(other, Money):
            self._require_same_currency(other)
            if other.amount == 0:
                raise ZeroDivisionError("division by zero amount")
            return self.amount / other.amount
        divisor = _to_decimal(other)
        if divisor == 0:
            raise ZeroDivisionError("division by zero")
        return Money(self.amount / divisor, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.amount, self.currency)

    # -- comparison ------------------------------------------------------
    def __lt__(self, other: Any) -> bool:
        return self.amount < self._comparable(other)

    def __le__(self, other: Any) -> bool:
        return self.amount <= self._comparable(other)

    def __gt__(self, other: Any) -> bool:
        return self.amount > self._comparable(other)

    def __ge__(self, other: Any) -> bool:
        return self.amount >= self._comparable(other)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Money):
            return self.amount == other.amount and self.currency == other.currency
        return self.amount == _to_decimal(other)

    def __hash__(self) -> int:
        return hash((self.amount.normalize(), self.currency))

    # -- presentation ----------------------------------------------------
    def rounded(self, places: int = 2) -> Money:
        exponent = Decimal(1).scaleb(-places)
        return Money(self.amount.quantize(exponent), self.currency)

    def format(self, places: int = 2) -> str:
        rounded = self.rounded(places)
        symbols = {"AUD": "A$", "USD": "US$", "EUR": "EUR ", "GBP": "GBP "}
        prefix = symbols.get(self.currency, f"{self.currency} ")
        sign = "-" if rounded.amount < 0 else ""
        return f"{sign}{prefix}{abs(rounded.amount):,.2f}"

    def to_dict(self) -> dict[str, Any]:
        return {"amount": str(self.rounded(2).amount), "currency": self.currency}

    def __str__(self) -> str:
        return self.format()

    # -- internals -------------------------------------------------------
    def _comparable(self, other: Any) -> Decimal:
        if isinstance(other, Money):
            self._require_same_currency(other)
            return other.amount
        return _to_decimal(other)

    def _require_same_currency(self, other: Money) -> None:
        if other.currency != self.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} and {other.currency}: a conversion rate and "
                "date are required, and the calculation engine does not invent either"
            )


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return Decimal(int(value))
    if isinstance(value, (int, str)):
        try:
            return Decimal(value)
        except InvalidOperation as exc:  # pragma: no cover - defensive
            raise ValueError(f"cannot interpret {value!r} as a decimal") from exc
    if isinstance(value, float):
        # str() first: Decimal(0.1) would carry the binary error into the decision
        return Decimal(repr(value))
    raise TypeError(f"cannot interpret {value!r} as a number")


__all__ = ["CurrencyMismatchError", "Money"]
