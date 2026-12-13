# -*- coding: utf-8 -*-
"""
Created on Tues Mar 24 2026
@name:   Greek Objects
@author: Jack Kirby Cook
@file:   options/greeks/__init__.py

"""

import numpy as np
import pandas as pd
import enum as Enum
from numba import njit

import options.greeks.blackscholes as bsm
import options.greeks.black76 as b76
from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.dispatchers import ValueDispatcher
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["GreekCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True)
def delta_blackscholes(xo, k, τ, σ, i, r, q):
    Δ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Δ[idx] = bsm.delta(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Δ

@njit(cache=True)
def delta_black76(xt, k, τ, σ, i, b):
    Δ = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)): Δ[idx] = bsm.delta(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return Δ


@njit(cache=True)
def gamma_blackscholes(xo, k, τ, σ, i, r, q):
    Γ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Γ[idx] = bsm.gamma(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Γ

@njit(cache=True)
def gamma_black76(xt, k, τ, σ, i, b):
    Γ = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)): Γ[idx] = bsm.gamma(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return Γ


@njit(cache=True)
def theta_blackscholes(xo, k, τ, σ, i, r, q):
    Θ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Θ[idx] = bsm.theta(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Θ


@njit(cache=True)
def rho_blackscholes(xo, k, τ, σ, i, r, q):
    Ρ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Ρ[idx] = bsm.theta(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Ρ


@njit(cache=True)
def vega_blackscholes(xo, k, τ, σ, i, r, q):
    V = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): V[idx] = bsm.gamma(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return V

@njit(cache=True)
def vega_black76(xt, k, τ, σ, i, b):
    V = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)): V[idx] = bsm.gamma(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return V


@njit(cache=True)
def vomma_blackscholes(xo, k, τ, σ, i, r, q):
    Φ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Φ[idx] = bsm.gamma(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Φ

@njit(cache=True)
def vomma_black76(xt, k, τ, σ, i, b):
    Φ = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)): Φ[idx] = bsm.gamma(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return Φ


@njit(cache=True)
def vanna_blackscholes(xo, k, τ, σ, i, r, q):
    Ψ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Ψ[idx] = bsm.gamma(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Ψ

@njit(cache=True)
def vanna_black76(xt, k, τ, σ, i, b):
    Ψ = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)): Ψ[idx] = bsm.gamma(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return Ψ


@njit(cache=True)
def charm_blackscholes(xo, k, τ, σ, i, r, q):
    Χ = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): Χ[idx] = bsm.theta(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return Χ


class GreekAlgorithm(Enum): BLACKSCHOLES, BLACK76 = range(2)
class GreekError(Exception): pass
class GreekAlgorithmError(GreekError): pass
class GreekFunctionError(GreekError): pass


blackscholes = {"delta": delta_blackscholes, "gamma": gamma_blackscholes, "theta": theta_blackscholes, "rho": rho_blackscholes, "vega": vega_blackscholes, "vomma": vomma_blackscholes, "vanna": vanna_blackscholes, "charm": charm_blackscholes}
black76 = {"delta": delta_black76, "gamma": gamma_black76, "vega": vega_black76, "vomma": vomma_black76, "vanna": vanna_black76}
algorithms = {GreekAlgorithm.BLACKSCHOLES: blackscholes, GreekAlgorithm.BLACK76: black76}


class GreekCalculator(LoggingMixin):
    def __init__(self, *args, algorithm, signature, **kwargs):
        super().__init__(*args, **kwargs)
        volatility, greeks = str(signature).split('->')
        greeks = str(greeks).split(",")
        if algorithm not in algorithms.keys(): raise GreekFunctionError()
        try: greeks = {greek: algorithms[algorithm][greek] for greek in greeks}
        except KeyError: raise GreekAlgorithmError()
        self.__volatility = volatility
        self.__greeks = greeks
        self.__algorithm = algorithm

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, /, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        greeks = self.execute(options, algorithm=self.algorithm, **kwargs)
        greeks = pd.DataFrame(dict(greeks), index=options.index)
        options = pd.concat([options, greeks], axis=1)
        return options

    @ValueDispatcher(locator="algorithm")
    def execute(self, options, /, algorithm, **kwargs): raise ValueError(algorithm)

    @execute.register(GreekAlgorithm.BLACKSCHOLES)
    def blackscholes(self, options, /, **kwargs):
        σ = options[self.volatility].to_numpy(np.float64)
        xo = options["spot"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        τ = options["tau"].to_numpy(np.float64)
        r = options["interest"].to_numpy(np.float64)
        q = options["dividends"].to_numpy(np.float64)
        for greek, function in self.greeks.items():
            yield greek, function(xo, k, τ, σ, i, r, q)

    @execute.register(GreekAlgorithm.BLACK76)
    def black76(self, options, /, **kwargs):
        σ = options[self.volatility].to_numpy(np.float64)
        xt = options["forward"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        τ = options["tau"].to_numpy(np.float64)
        r = options["interest"].to_numpy(np.float64)
        q = options["dividends"].to_numpy(np.float64)
        for greek, function in self.greeks.items():
            yield greek, function(xt, k, τ, σ, i, r, q)

    @property
    def volatility(self): return self.__volatility
    @property
    def algorithm(self): return self.__algorithm
    @property
    def greeks(self): return self.__greeks


