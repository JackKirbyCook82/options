# -*- coding: utf-8 -*-
"""
Created on Tues Mar 24 2026
@name:   Volatility Objects
@author: Jack Kirby Cook
@file:   options/volatility.py

"""

import numpy as np
import pandas as pd
from numba import njit

from options.math import Method, volatility
from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.dispatchers import ValueDispatcher
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["ImpliedVolatilityCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True)
def blackscholes(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    σ = np.empty(len(yo), dtype=np.float64)
    for idx in range(len(yo)):
        σ[idx] = volatility.blackscholes.implied(yo[idx], xo[idx], k[idx], τ[idx], i[idx], r[idx], q[idx], low=low, high=high, tol=tol, iters=iters)
    return σ

@njit(cache=True)
def black76(yo, xt, k, τ, i, b, /, low, high, tol, iters):
    σ = np.empty(len(yo), dtype=np.float64)
    for idx in range(len(yo)):
        σ[idx] = volatility.black76.implied(yo[idx], xt[idx], k[idx], τ[idx], i[idx], b[idx], low=low, high=high, tol=tol, iters=iters)
    return σ


class ImpliedVolatilityCalculator(LoggingMixin):
    def __init__(self, *args, low=1e-4, high=5.0, tol=1e-10, iters=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.__hyperparams = dict(low=low, high=high, tol=tol, iters=iters)

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, /, method, valuation, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        method = Method(method) if isinstance(method, str) else method
        options[valuation] = self.execute(options, method=method, **kwargs)
        return options

    @ValueDispatcher(locator="method")
    def execute(self, options, /, method, price, **kwargs): raise ValueError(method)

    @execute.register(Method.BlackScholes)
    def blackscholes(self, options, /, price, **kwargs):
        yo = options[price].to_numpy(np.float64)
        xo = options["spot"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        σ = options[volatility].to_numpy(np.float64)
        τ = options["tau"].to_numpy(np.float64)
        r = options["interest"].to_numpy(np.float64)
        q = options["dividends"].to_numpy(np.float64)
        return blackscholes(yo, xo, k, τ, i, r, q, **self.hyperparams)

    @execute.register(Method.Black76)
    def black76(self, options, /, price, **kwargs):
        yo = options[price].to_numpy(np.float64)
        xt = options["forward"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        σ = options[volatility].to_numpy(np.float64)
        τ = options["tau"].to_numpy(np.float64)
        b = options["discount"].to_numpy(np.float64)
        return black76(yo, xt, k, τ, i, b, **self.hyperparams)

    @property
    def hyperparams(self): return self.__hyperparams



