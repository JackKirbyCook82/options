# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   Black76 Option Greek Objects
@author: Jack Kirby Cook
@file:   options/greeks/black76.py

"""

import math
from numba import njit

import options.valuations.black76 as valuations

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = []
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True, inline="always")
def delta(xt, k, τ, σ, i, b):
    if not valuations.valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xt, k, τ, σ)
    return i * valuations.normcdf(i * zx)

@njit(cache=True, inline="always")
def gamma(xt, k, τ, σ, i, b):
    if not valuations.valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xt, k, τ, σ)
    return valuations.normpdf(zx) / (b * xt * σ * math.sqrt(τ))

@njit(cache=True, inline="always")
def vega(xt, k, τ, σ, i, b):
    if not valuations.valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xt, k, τ, σ, i, b)
    return b * xt * valuations.normpdf(zx) * math.sqrt(τ)

@njit(cache=True, inline="always")
def vomma(xt, k, τ, σ, i, b):
    if not valuations.valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xt, k, τ, σ)
    zk = zx - σ * math.sqrt(τ)
    dydσ = vega(xt, k, τ, σ, i, b)
    return dydσ * zx * zk / σ

@njit(cache=True, inline="always")
def vanna(xt, k, τ, σ, i, b):
    if not valuations.valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xt, k, τ, σ)
    zk = zx - σ * math.sqrt(τ)
    return - valuations.normpdf(zx) * zk / σ

