# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   BlackScholes Option Valuation Objects
@author: Jack Kirby Cook
@file:   options/valuations/blackscholes.py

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
def discount(ρ, τ): return math.exp(-ρ * τ)

@njit(cache=True, inline="always")
def valid(xo, k, τ, i, r, q):
    finite = (math.isfinite(xo) and math.isfinite(k) and math.isfinite(τ) and math.isfinite(r) and math.isfinite(q))
    positive = (xo > 0.0 and k > 0.0 and τ > 0.0 and r >= 0.0 and q >= 0.0)
    option = (i == 1 or i == -1)
    return finite and positive and option

@njit(cache=True, inline="always")
def zitm(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    return (math.log(xo / k) + (r - q + 0.5 * σ * σ) * τ) / σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def zotm(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    return zitm(xo, k, τ, σ, i, r, q) - σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def intrinsic(xo, k, τ, i, r, q):
    return max(0.0, i * xo * discount(q, τ) - i * k * discount(r, τ))

@njit(cache=True, inline="always")
def extrinsic(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    if σ == 0.0: return intrinsic(xo, k, τ, i, r, q)
    zx = zitm(xo, k, τ, σ, i, r, q)
    zk = zx - σ * math.sqrt(τ)
    return i * (xo * discount(q, τ) * normcdf(i * zx) - k * discount(r, τ) * normcdf(i * zk))

