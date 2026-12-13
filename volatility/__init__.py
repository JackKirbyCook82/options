# -*- coding: utf-8 -*-
"""
Created on Tues Mar 24 2026
@name:   Option Volatility Objects
@author: Jack Kirby Cook
@file:   options/volatility/__init__.py

"""

import numpy as np
import pandas as pd
from enum import Enum
from numba import njit

import options.volatility.blackscholes as bsm
import options.volatility.black76 as b76
from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.dispatchers import ValueDispatcher
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["VolatilityMethod", "VolatilityCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True)
def volatility_blackscholes(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    σ = np.empty(len(yo), dtype=np.float64)
    for idx in range(len(yo)): σ[idx] = bsm.implied(yo[idx], xo[idx], k[idx], τ[idx], i[idx], r[idx], q[idx], low=low, high=high, tol=tol, iters=iters)
    return σ

@njit(cache=True)
def volatility_black76(yo, xt, k, τ, i, b, /, low, high, tol, iters):
    σ = np.empty(len(yo), dtype=np.float64)
    for idx in range(len(yo)): σ[idx] = b76.implied(yo[idx], xt[idx], k[idx], τ[idx], i[idx], b[idx], low=low, high=high, tol=tol, iters=iters)
    return σ


class VolatilityAlgorithm(Enum): BLACKSCHOLES, BLACK76 = range(2)
class VolatilityError(Exception): pass
class VolatilityAlgorithmError(VolatilityError): pass


class VolatilityMethod(Enum): BLACKSCHOLES, BLACK76 = range(2)
class VolatilityCalculator(LoggingMixin):
    def __init__(self, *args, algorithm, signature, low=1e-4, high=5.0, tol=1e-10, iters=10, **kwargs):
        super().__init__(*args, **kwargs)
        valuation, volatility = str(signature).split("->")
        self.__hyperparams = dict(low=low, high=high, tol=tol, iters=iters)
        self.__volatility = volatility
        self.__valuation = valuation
        self.__algorithm = algorithm

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, /, method, volatility, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        options[self.volatility] = self.execute(options, algorithm=self.algorithm, **kwargs)
        return options

    @ValueDispatcher(locator="algorithm")
    def execute(self, options, /, method, **kwargs): raise ValueError(method)

    @execute.register(VolatilityAlgorithm.BLACKSCHOLES)
    def blackscholes(self, options, /, **kwargs):
        yo = options[self.valuation].to_numpy(np.float64)
        xo = options["spot"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        τ = options["tau"].to_numpy(np.float64)
        r = options["interest"].to_numpy(np.float64)
        q = options["dividends"].to_numpy(np.float64)
        return volatility_blackscholes(yo, xo, k, τ, i, r, q, **self.hyperparams)

    @execute.register(VolatilityAlgorithm.BLACK76)
    def black76(self, options, /, **kwargs):
        yo = options[self.valuation].to_numpy(np.float64)
        xt = options["forward"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        τ = options["tau"].to_numpy(np.float64)
        b = options["discount"].to_numpy(np.float64)
        return volatility_black76(yo, xt, k, τ, i, b, **self.hyperparams)

    @property
    def hyperparams(self): return self.__hyperparams
    @property
    def volatility(self): return self.__volatility
    @property
    def valuation(self): return self.__valuation
    @property
    def algorithm(self): return self.__algorithm


