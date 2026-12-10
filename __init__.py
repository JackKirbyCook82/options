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
__all__ = ["TenureCalculator", "MoneynessCalculator", "MarketCalculator", "SanityFilter", "ViabilityFilter", "ViabilityMetrics"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


nyse = calenders.get_calendar("NYSE")


class OptionCalculator(DataframeEquation, LoggingMixin):
    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], title="Calculated")
    def __call__(self, options, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        calculated = self.execute(options, **kwargs)
        options = pd.concat([options, calculated], axis=1)
        return options


class TenureCalculator(OptionCalculator, variables=["tau"]):
    trading = lambda expire, today: pd.to_datetime(expire).apply(lambda ending: len(nyse.valid_days(start_date=pd.Timestamp(today) + pd.Timedelta(days=1), end_date=ending)))
    business = lambda expire, today: np.busday_count(np.datetime64(today) + np.timedelta64(1, "D"), pd.to_datetime(expire).values.astype("datetime64[D]") + np.timedelta64(1, "D"))
    calender = lambda expire, today: (pd.to_datetime(expire) - pd.Timestamp(today)).dt.days
    tau = lambda trading: (trading / 252).where(trading > 0)


class MarketCalculator(OptionCalculator, variables=["tightness", "activity", "market", "gap"]):
    activity = lambda supply, demand: np.minimum(supply, demand) / (np.maximum(supply, demand) + 10)
    tightness = lambda gap, market: gap / market
    mean = lambda bid, ask, supply, demand: ((bid * demand) + (ask * supply)) / (demand + supply)
    median = lambda bid, ask: (bid + ask) / 2
    market = lambda median: median
    gap = lambda bid, ask: ask - bid


class MoneynessCalculator(OptionCalculator, variables=["forwardmoney", "spotmoney", "forwardsigma", "spotsigma"]):
    forwardmoney = lambda forward, strike: np.log(forward / strike.astype(float))
    spotmoney = lambda spot, strike: np.log(spot / strike.astype(float))
    forwardsigma = lambda forwardmoney, volatility, tau: forwardmoney / (volatility * np.sqrt(tau))
    spotsigma = lambda spotmoney, volatility, tau: spotmoney / (volatility * np.sqrt(tau))


class SanityFilter(DataframeEquation, LoggingMixin, defaults={"size": 1}):
    sanity = lambda supplied, demanded, bided, asked, realistic: np.logical_and.reduce([supplied, demanded, bided, asked, realistic])
    supplied = lambda supply, /, size: supply.notna() & (supply >= size)
    demanded = lambda demand, /, size: demand.notna() & (demand >= size)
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


class ViabilityMetrics(Metrics, variables=[Variables.ForwardSigma, Variables.Tightness, Variables.Activity]): pass
class ViabilityFilter(DataframeEquation, LoggingMixin):
    viable = lambda money, tight, active: np.logical_or.reduce([money, tight, active])
    money = lambda forwardsigma, /, metrics: np.isfinite(forwardsigma) & (forwardsigma.abs() <= float(metrics.forwardsigma))
    tight = lambda tightness, /, metrics: np.isfinite(tightness) & (tightness.abs() <= float(metrics.tightness))
    active = lambda activity, /, metrics: np.isfinite(activity) & (activity.abs() <= float(metrics.activity))

    def __init__(self, *args, metrics, **kwargs):
        super().__init__(*args, **kwargs)
        self.__metrics = metrics

    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], Collection[Variables.Expire], sizing=LoggingSizing.BOTH, percentage=True, title="Filtered")
    def __call__(self, options, **kwargs):
        if options is None: return None
        assert isinstance(options, pd.DataFrame)
        if options.empty: return None
        parameters = dict(metrics=self.metrics)
        measures = self.metrics(options)
        strings = list(map(str, measures))
        self.console(*strings, title="Filtered")
        viability = self.execute(options, **parameters, **kwargs)["viability"]
        filtered = options.where(viability).dropna(how="all", inplace=False)
        if filtered.empty: return None
        return filtered

    @property
    def metrics(self): return self.__metrics



