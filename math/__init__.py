# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   Option Math Objects
@author: Jack Kirby Cook
@file:   options/math/.__init__.py

"""

from enum import StrEnum
from types import SimpleNamespace

import options.math.blackscholes as bs
import options.math.black76 as b76

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["Method", "valuations", "greeks", "volatility"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


Method = StrEnum("Method", ["BLACKSCHOLES", "BLACK76"])
valuations = SimpleNamespace(blackscholes=bs.valuations, black76=b76.valuations)
greeks = SimpleNamespace(blackscholes=b76.greeks, black76=b76.greeks)
volatility = SimpleNamespace(blackscholes=b76.volatility, black76=b76.volatility)

