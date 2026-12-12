# -*- coding: utf-8 -*-
"""
Created on Tues Mar 24 2026
@name:   Greek Objects
@author: Jack Kirby Cook
@file:   options/greeks.py

"""

import math
import numpy as np
import pandas as pd
from numba import njit

from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["GreekCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True)
def calculation(x, k, τ, σ, i, r, q):
    Δ = np.empty(len(x), dtype=np.float64)  # Delta, Δ = dy/dx
    Γ = np.empty(len(x), dtype=np.float64)  # Gamma, Γ = d²y/dx²
    Θ = np.empty(len(x), dtype=np.float64)  # Theta, Θ = dy/dτ
    Ρ = np.empty(len(x), dtype=np.float64)  # Rho, Ρ = dy/dr
    V = np.empty(len(x), dtype=np.float64)  # Vega, V = dy/dσ
    Φ = np.empty(len(x), dtype=np.float64)  # Vomma, Φ = d²y/dσ²
    Ψ = np.empty(len(x), dtype=np.float64)  # Vanna, Ψ = d²y/dx*dσ
    Χ = np.empty(len(x), dtype=np.float64)  # Charm, Χ = d²y/dx*dτ

    for idx in range(len(x)):
        Δ[idx] = delta(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        Γ[idx] = gamma(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        Θ[idx] = theta(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        Ρ[idx] = rho(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        V[idx] = vega(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        Φ[idx] = vomma(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        Ψ[idx] = vanna(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
        Χ[idx] = charm(x[idx], k[idx], τ[idx], σ[idx], i[idx], r, q)
    return Δ, Γ, Θ, Ρ, V, Φ, Ψ, Χ


class GreekError(Exception): pass
class GreekCalculator(LoggingMixin):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        calculated = ["delta", "gamma", "theta", "rho", "vega", "vomma", "vanna", "charm"]
        requesting = kwargs.get("greeks", calculated)
        if any([greek not in calculated for greek in requesting]): raise GreekError()
        self.__calculated = calculated
        self.__requesting = requesting

    # UPDATE W? CARRY
    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, /, interest, dividends, volatility, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        x = options["underlying"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        σ = options[volatility].to_numpy(np.float64)
        try: τ = options["tau"].dropna(inplace=False).to_numpy()
        except KeyError:
            try: τ = options["trading"].dropna(inplace=False).to_numpy() / 252
            except KeyError: τ = options["calender"].dropna(inplace=False).to_numpy() / 365
        calculated = list(calculation(x, k, τ, σ, i, float(interest), float(dividends)))
        calculated = dict(zip(self.calculated, calculated))
        greeks = {requested: calculated[requested] for requested in self.requesting}
        greeks = pd.DataFrame(greeks, index=options.index)
        options = pd.concat([options, greeks], axis=1)
        return options

    @property
    def calculated(self): return self.__calculated
    @property
    def requesting(self): return self.__requesting



