
# -*- coding: utf-8 -*-
"""
Created on Tues Mar 24 2026
@name:   Option Valuation Objects
@author: Jack Kirby Cook
@file:   options/valuations/__init__.py

"""

import numpy as np
import pandas as pd
from enum import Enum
from numba import njit

import options.valuations.blackscholes as bsm
import options.valuations.black76 as b76
from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.dispatchers import ValueDispatcher
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["ValuationMethod", "ValuationCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True)
def valuation_blackscholes(xo, k, τ, σ, i, r, q):
    yo = np.empty(len(xo), dtype=np.float64)
    for idx in range(len(xo)): yo[idx] = bsm.extrinsic(xo[idx], k[idx], τ[idx], σ[idx], i[idx], r[idx], q[idx])
    return yo

@njit(cache=True)
def valuation_black76(xt, k, τ, σ, i, b):
    yo = np.empty(len(xt), dtype=np.float64)
    for idx in range(len(xt)): yo[idx] = bsm.extrinsic(xt[idx], k[idx], τ[idx], σ[idx], i[idx], b[idx])
    return yo


class ValuationMethod(Enum): BLACKSCHOLES, BLACK76 = range(2)
class ValuationCalculator(LoggingMixin):
    def __init__(self, *args, method, signature, **kwargs):
        super().__init__(*args, **kwargs)
        volatility, valuation = str(signature).split('->')
        self.__volatility = volatility
        self.__valuation = valuation
        self.__method = method

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, /, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        options[self.valuation] = self.execute(options, method=self.method, **kwargs)
        return options

    @ValueDispatcher(locator="method")
    def execute(self, options, /, method, **kwargs): raise ValueError(method)

    @execute.register(ValuationMethod.BLACKSCHOLES)
    def blackscholes(self, options, /, **kwargs):
        σ = options[self.volatility].to_numpy(np.float64)
        xo = options["spot"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        τ = options["tau"].to_numpy(np.float64)
        r = options["interest"].to_numpy(np.float64)
        q = options["dividends"].to_numpy(np.float64)
        return valuation_blackscholes(xo, k, τ, σ, i, r, q)

    @execute.register(ValuationMethod.BLACK76)
    def black76(self, options, /, **kwargs):
        σ = options[self.volatility].to_numpy(np.float64)
        xt = options["forward"].to_numpy(np.float64)
        k = options["strike"].to_numpy(np.float64)
        i = options["right"].apply(int).to_numpy(np.int8)
        τ = options["tau"].to_numpy(np.float64)
        b = options["discount"].to_numpy(np.float64)
        return valuation_black76(xt, k, τ, σ, i, b)

    @property
    def volatility(self): return self.__volatility
    @property
    def valuation(self): return self.__valuation
    @property
    def method(self): return self.__method



