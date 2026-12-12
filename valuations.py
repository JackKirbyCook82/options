# -*- coding: utf-8 -*-
"""
Created on Tues Mar 24 2026
@name:   Valuation Objects
@author: Jack Kirby Cook
@file:   options/valuations.py

"""

import numpy as np
import pandas as pd
from numba import njit

from options.math import Method, valuations
from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.dispatchers import ValueDispatcher
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["ValuationCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True)
def blackscholes(xo, k, τ, σ, i, r, q):
    yo = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)):
        yo[idx] = valuations.blackscholes.extrinsic(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return yo

@njit(cache=True)
def black76(xt, k, τ, σ, i, b):
    yo = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)):
        yo[idx] = valuations.black76.extrinsic(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return yo


class ValuationCalculator(LoggingMixin):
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
    def execute(self, options, /, method, volatility, **kwargs): raise ValueError(method)

    @execute.register(Method.BlackScholes)
    def blackscholes(self, options, /, volatility, **kwargs):
        xo = options["spot"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        σ = options[volatility].to_numpy(np.float64)
        τ = options["tau"].to_numpy(np.float64)
        r = options["interest"].to_numpy(np.float64)
        q = options["dividends"].to_numpy(np.float64)
        return blackscholes(xo, k, τ, σ, i, r, q)

    @execute.register(Method.Black76)
    def black76(self, options, /, volatility, **kwargs):
        xt = options["forward"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        σ = options[volatility].to_numpy(np.float64)
        τ = options["tau"].to_numpy(np.float64)
        b = options["discount"].to_numpy(np.float64)
        return black76(xt, k, τ, σ, i, b)








