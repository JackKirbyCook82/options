# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   Black76 Option Valuation Objects
@author: Jack Kirby Cook
@file:   options/valuations/black76.py

"""

import math
from numba import njit

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["extrinsic", "intrinsic"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True, inline="always")
def normcdf(z): return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

@njit(cache=True, inline="always")
def normpdf(z): return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

@njit(cache=True, inline="always")
def valid(xt, k, τ, i, b):
    finite = (math.isfinite(xt) and math.isfinite(k) and math.isfinite(τ) and math.isfinite(b))
    positive = (xt > 0.0 and k > 0.0 and τ > 0.0 and b >= 0.0)
    option = (i == 1 or i == -1)
    return finite and positive and option

@njit(cache=True, inline="always")
def zitm(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    return (math.log(xt / k) + 0.5 * σ * σ * τ) / σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def zotm(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    return zitm(xt, k, τ, σ) - σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def intrinsic(xt, k, τ, i, b):
    return b * max(0.0, i * (xt - k))

@njit(cache=True, inline="always")
def extrinsic(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    if σ == 0.0: return intrinsic(xt, k, τ, i, b)
    zx = zitm(xt, k, τ, σ, i, b)
    zk = zx - σ * math.sqrt(τ)
    return i * b * (xt * normcdf(i * zx) - k * normcdf(i * zk))

