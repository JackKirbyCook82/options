# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   BlackScholes Option Volatility Objects
@author: Jack Kirby Cook
@file:   options/volatility/blackscholes.py

"""

import math
from numba import njit

import options.valuations.blackscholes as valuations
import options.greeks.blackscholes as greeks

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["implied"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True, inline="always")
def boundary(xo, k, τ, i, r, q):
    yl = valuations.intrinsic(xo, k, τ, i, r, q)
    yh = xo * valuations.discount(q, τ) if i == 1 else k * valuations.discount(r, τ)
    return yl, yh

@njit(cache=True, inline="always")
def adaptive(xo, k, τ):
    xk = abs(math.log(xo / k))
    τ = max(τ, 1.0 / 252.0)
    return min(math.sqrt((10.0 + 2.0 * xk) / τ), 20.0)

@njit(cache=True, inline="always")
def brenner(yo, xo, k, τ, i, r, q, /, low, high):
    yτ = valuations.intrinsic(xo, k, τ, i, r, q)
    dy = max(yo - yτ, 1e-12)
    xq = max(xo * valuations.discount(q, τ), 1e-12)
    σ = math.sqrt(2.0 * math.pi / max(τ, 1e-12)) * dy / xq
    if not math.isfinite(σ): σ = 0.2
    return min(max(σ, low), high)

@njit(cache=True)
def newton(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    σ = brenner(yo, xo, k, τ, i, r, q, low, high)
    for _ in range(iters):
        err = valuations.extrinsic(xo, k, τ, σ, i, r, q) - yo
        if not math.isfinite(err): return math.nan
        if abs(err) <= tol: return σ
        dydσ = greeks.vega(xo, k, τ, σ, i, r, q)
        if not math.isfinite(dydσ) or dydσ <= 1e-12: return math.nan
        step = err / dydσ
        limit = 0.5 * max(σ, 0.10)
        step = min(max(step, -limit), limit)
        update = σ - step
        if not math.isfinite(update): return math.nan
        if update <= low: update = 0.5 * (σ + low)
        elif update >= high: update = 0.5 * (σ + high)
        if abs(update - σ) <= 1e-10:
            err = valuations.extrinsic(xo, k, τ, σ, i, r, q) - yo
            if abs(err) <= tol: return update
            return math.nan
        σ = update
    err = valuations.extrinsic(xo, k, τ, σ, i, r, q) - yo
    if abs(err) <= tol: return σ
    return math.nan

@njit(cache=True)
def bisection(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    yl = valuations.extrinsic(xo, k, τ, low, i, r, q) - yo
    yh = valuations.extrinsic(xo, k, τ, high, i, r, q) - yo
    if not math.isfinite(yl): return math.nan
    if not math.isfinite(yh): return math.nan
    if abs(yl) == 0.0: return low
    if abs(yh) == 0.0: return high
    if yl * yh > 0.0: return math.nan
    a, h = low, high
    fa = yl
    for _ in range(iters):
        m = 0.5 * (a + h)
        fm = valuations.extrinsic(xo, k, τ, m, i, r, q) - yo
        if not math.isfinite(fm): return math.nan
        if abs(fm) <= tol: return m
        if fa * fm <= 0.0: h = m
        else: a, fa = m, fm
    m = 0.5 * (a + h)
    if abs(valuations.extrinsic(xo, k, τ, low, i, r, q) - yo) <= tol: return m
    return math.nan

@njit(cache=True)
def implied(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(yo) or yo < 0.0: return math.nan
    if low <= 0.0 or high <= low: return math.nan
    yl, yh = boundary(xo, k, τ, i, r, q)
    if yo < yl - tol or yo > yh + tol: return math.nan
    if abs(yo - yl) <= tol: return 0.0
    σh = min(high, adaptive(xo, k, τ))
    if σh <= low: σh = high
    if valuations.extrinsic(xo, k, τ, σh, i, r, q) - yo < 0.0: σh = high
    σ = newton(yo, xo, k, τ, i, r, q, low=low, high=σh, tol=tol, iters=iters)
    if math.isfinite(σ): return σ
    return bisection(yo, xo, k, τ, i, r, q, low=low, high=σh, tol=tol, iters=max(100, iters))



