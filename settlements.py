# -*- coding: utf-8 -*-
"""
Created on Weds Nov 4 2026
@name:   Settlement Objects
@author: Jack Kirby Cook
@file:   options/settlements.py

"""

import numpy as np
import pandas_market_calendars as calendar
from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta as Timedelta
from collections import OrderedDict as ODict

from support.custom import NumberRange, DateRange
from support.mixins import LoggingMixin
from support.pipeline import Pipelines
from support.equations import Equation

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["SettlementCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


nyse = calendar.get_calendar("NYSE")


@dataclass(frozen=True, slots=True)
class Settlement:
    expire: Date; strike: NumberRange

    def __str__(self):
        expire = self.expire.strftime('%Y/%m/%d')
        strikes = str(self.strike)
        return f"{expire}|{strikes}"


@dataclass
class Settlements:
    aslist: list

    def __post_init__(self):
        self.asdict = ODict([(settlement.expire, settlement.strike) for settlement in self.aslist])

    def __len__(self): return len(self.aslist)
    def __iter__(self): return iter(self.aslist)

    def __contains__(self, settlement):
        assert isinstance(settlement, tuple) and len(settlement) == 2
        expire, strike = settlement
        strikes = self.asdict.get(expire)
        return strikes is not None and strike in strikes


class SettlementCalculator(Equation, LoggingMixin, variables=["strike"]):
    tau = lambda today, expire: len(nyse.valid_days(start_date=today + Timedelta(days=1), end_date=expire)) / 252
    strike = lambda forward, zscore, tau, volatility: forward * np.exp(zscore * volatility * np.sqrt(tau))
    forward = lambda underlying, expire, /, dividends: dividends.forward(underlying, expire)

    def __init__(self, *args, today, zscore, **kwargs):
        super().__init__(*args, **kwargs)
        self.__zscores = NumberRange.create([-zscore, +zscore])
        self.__today = today

    @Pipelines.Function(locator=0)
    def __call__(self, expires, /, **kwargs):
        if expires is None: return None
        assert isinstance(expires, (DateRange, list))
        if isinstance(expires, DateRange): expires = expires.tolist(interval=Timedelta(days=1))
        assert all([isinstance(expire, Date) for expire in expires])
        if not bool(expires): return None
        settlements = self.calculator(expires, **kwargs)
        settlements = list(settlements)
        return Settlements(settlements)

    def calculator(self, expires, /, underlying, dividends, volatility, **kwargs):
        parameters = dict(today=self.today, underlying=underlying, dividends=dividends, volatility=volatility)
        for expire in expires:
            minimum = self.evaluate(expire=expire, zscore=-self.zscores.minimum, **parameters)["strike"]
            maximum = self.evaluate(expire=expire, zscore=+self.zscores.maximum, **parameters)["strike"]
            strikes = NumberRange.create([minimum, maximum])
            settlement = Settlement(expire, strikes)
            self.console(f"{expire.strftime('%Y/%m/%d')}, {strikes.minimum:.2f}->{strikes.maximum:.2f}", title="Calculated")
            yield settlement

    @property
    def zscores(self): return self.__zscores
    @property
    def today(self): return self.__today



