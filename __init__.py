# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 2026
@name:   Option Objects
@author: Jack Kirby Cook
@file:   options/__init__.py

"""

import numpy as np
import pandas as pd
import pandas_market_calendars as calenders

from finance.variables import Collection, Metrics, Variables
from finance.console import LoggingDecorators, LoggingSizing
from support.equations import DataframeEquation
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["OptionCalculator", "SanityFilter", "ViabilityFilter", "ViabilityMetrics"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


nyse = calenders.get_calendar("NYSE")


class TenureCalculator(DataframeEquation, LoggingMixin, variables=[]):
    trading = lambda expire, today: pd.to_datetime(expire).apply(lambda ending: len(nyse.valid_days(start_date=pd.Timestamp(today) + pd.Timedelta(days=1), end_date=ending)))
    business = lambda expire, today: np.busday_count(np.datetime64(today) + np.timedelta64(1, "D"), pd.to_datetime(expire).values.astype("datetime64[D]") + np.timedelta64(1, "D"))
    calender = lambda expire, today: (pd.to_datetime(expire) - pd.Timestamp(today)).dt.days


class MarketCalculator(DataframeEquation, LoggingMixin, variables=[]):
    mean = lambda bid, ask, supply, demand: ((bid * demand) + (ask * supply)) / (demand + supply)
    market = lambda bid, ask: (bid + ask) / 2
    gap = lambda bid, ask: ask - bid


class


class OptionCalculator(DataframeEquation, LoggingMixin, variables=["sigma", "moneyness", "activity", "tightness", "market", "gap", "tau"]):

    tau = lambda trading: (trading / 252).where(trading > 0)
    sigma = lambda forward, strike, tau, volatility: np.abs(np.log(strike / forward)) / (volatility * np.sqrt(tau))
    moneyness = lambda underlying, strike: np.log(underlying / strike.astype(float))
    activity = lambda supply, demand: np.minimum(supply, demand) / (np.maximum(supply, demand) + 10)
    tightness = lambda gap, market: gap / market
    forward = lambda underlying, expire, /, carry: carry.forward(underlying, expire)

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        calculated = self.execute(options, **kwargs)
        options = pd.concat([options, calculated], axis=1)
        return options


class SanityFilter(DataframeEquation, LoggingMixin, defaults={"size": 1}):
    sanity = lambda supplied, demanded, bided, asked, realistic: np.logical_and.reduce([supplied, demanded, bided, asked, realistic])
    supplied = lambda supply, *, size: supply.notna() & (supply >= size)
    demanded = lambda demand, *, size: demand.notna() & (demand >= size)
    bided = lambda bid: bid.notna() & np.isfinite(bid) & (bid >= 0)
    asked = lambda ask: ask.notna() & np.isfinite(ask) & (ask >= 0)
    realistic = lambda bid, ask: ask > bid

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], sizing=LoggingSizing.BOTH, percentage=True, title="Filtered")
    def __call__(self, options, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        sanity = self.execute(options, **kwargs)["sanity"]
        filtered = options.where(sanity).dropna(how="all", inplace=False)
        if filtered.empty: return None
        return filtered


class ViabilityMetrics(Metrics, variables=[Variables.Sigma, Variables.Tightness, Variables.Activity]): pass
class ViabilityFilter(LoggingMixin):
    def __init__(self, *args, metrics, **kwargs):
        super().__init__(*args, **kwargs)
        self.__metrics = metrics

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], sizing=LoggingSizing.BOTH, percentage=True, title="Filtered")
    def __call__(self, options, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        measures = self.metrics(options)
        strings = list(map(str, measures))
        self.console(*strings, title="Filtered")
        viability = self.execute(options, **kwargs)
        filtered = options.where(viability).dropna(how="all", inplace=False)
        if filtered.empty: return None
        return filtered

    def execute(self, options, **kwargs):
        sigma = np.isfinite(options["sigma"]) & (options["sigma"] <= self.metrics.sigma)
        tightness = options["tightness"] <= self.metrics.tightness
        activity = options["activity"] >= self.metrics.activity
        viability = sigma & tightness & activity
        return viability

    @property
    def metrics(self): return self.__metrics



