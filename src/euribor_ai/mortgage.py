"""Exact monthly simulation of a Spanish annuity mortgage (French amortisation system).

Fixed loan: one rate for the whole term.
Variable loan: the initial variable rate for the first 12 months, then reset every 12
months to 12-month Euribor (monthly average of the reset month) + the spread fixed at
signing, with a floor at zero. At each reset the payment is recomputed over the remaining
term, as Spanish variable mortgages do.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def annuity_payment(balance: float, annual_rate_pct: float, months_left: int) -> float:
    i = annual_rate_pct / 1200.0
    if abs(i) < 1e-12:
        return balance / months_left
    return balance * i / (1 - (1 + i) ** (-months_left))


def simulate(rates_by_year: list[float], horizon_years: int,
             amount: float = C.LOAN_AMOUNT, term_years: int = C.LOAN_TERM_YEARS) -> dict:
    """Simulate the first `horizon_years` of the loan.

    rates_by_year[k] is the annual rate (%) applied in loan year k.
    Returns interest paid, the list of monthly payments and the remaining balance.
    """
    balance, months_left = amount, term_years * 12
    interest_paid, payments = 0.0, []
    for k in range(horizon_years):
        rate = max(rates_by_year[k], C.RATE_FLOOR)
        pay = annuity_payment(balance, rate, months_left)
        for _ in range(12):
            interest = balance * rate / 1200.0
            interest_paid += interest
            balance -= pay - interest
            months_left -= 1
            payments.append(pay)
    return {"interest": interest_paid, "payments": np.array(payments), "balance": balance}


def variable_path(initial_rate: float, spread: float, future_euribor: list[float]) -> list[float]:
    """Year-by-year rates of a variable loan: initial rate, then Euribor(reset) + spread."""
    return [initial_rate] + [e + spread for e in future_euribor]
