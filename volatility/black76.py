# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   Black76 Option Volatility Objects
@author: Jack Kirby Cook
@file:   options/volatility/black76.py

"""

import math
from numba import njit

import options.valuations.black76 as valuations
import options.greeks.black76 as greeks

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["implied"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True, inline="always")
def boundary(xt, k, τ, i, b):
    yl = valuations.intrinsic(xt, k, τ, i, b)
    yh = b * xt if i == 1 else b * k
    return yl, yh

@njit(cache=True, inline="always")
def adaptive(xt, k, τ):
    xk = abs(math.log(xt / k))
    τ = max(τ, 1.0 / 252.0)
    return min(math.sqrt((10.0 + 2.0 * xk) / τ), 20.0)

@njit(cache=True, inline="always")
def brenner(yo, xt, k, τ, i, b, /, low, high):
    yτ = valuations.intrinsic(xt, k, τ, i, b)
    dy = max(yo - yτ, 1e-12)
    xb = max(b * xt, 1e-12)
    σ = (math.sqrt(2.0 * math.pi / max(τ, 1e-12)) * dy / xb)
    if not math.isfinite(σ): σ = 0.2
    return min(max(σ, low), high)

@njit(cache=True)
def newton(yo, xt, k, τ, i, b, /, low, high, tol, iters):
    σ = brenner(yo, xt, k, τ, i, b, low, high)
    for _ in range(iters):
        err = valuations.extrinsic(xt, k, τ, σ, i, b) - yo
        if not math.isfinite(err): return math.nan
        if abs(err) <= tol: return σ
        dydσ = greeks.vega(xt, k, τ, σ, i, b)
        if not math.isfinite(dydσ) or dydσ <= 1e-12: return math.nan
        step = err / dydσ
        limit = 0.5 * max(σ, 0.10)
        step = min(max(step, -limit), limit)
        update = σ - step
        if not math.isfinite(update): return math.nan
        if update <= low: update = 0.5 * (σ + low)
        elif update >= high: update = 0.5 * (σ + high)
        if abs(update - σ) <= 1e-10:
            err = valuations.extrinsic(xt, k, τ, update, i, b) - yo
            if abs(err) <= tol: return update
            return math.nan
        σ = update
    err = valuations.extrinsic(xt, k, τ, σ, i, b) - yo
    if abs(err) <= tol: return σ
    return math.nan

@njit(cache=True)
def bisection(yo, xt, k, τ, i, b, /, low, high, tol, iters):
    yl = valuations.extrinsic(xt, k, τ, low, i, b) - yo
    yh = valuations.extrinsic(xt, k, τ, high, i, b) - yo
    if not math.isfinite(yl): return math.nan
    if not math.isfinite(yh): return math.nan
    if abs(yl) <= tol: return low
    if abs(yh) <= tol: return high
    if yl * yh > 0.0: return math.nan
    a, h = low, high
    fa = yl
    for _ in range(iters):
        m = 0.5 * (a + h)
        fm = valuations.extrinsic(xt, k, τ, m, i, b) - yo
        if not math.isfinite(fm): return math.nan
        if abs(fm) <= tol: return m
        if fa * fm <= 0.0: h = m
        else: a, fa = m, fm
    m = 0.5 * (a + h)
    if abs(valuations.extrinsic(xt, k, τ, m, i, b) - yo) <= tol: return m
    return math.nan

@njit(cache=True)
def implied(yo, xt, k, τ, i, b, /, low, high, tol, iters):
    if not valuations.valid(xt, k, τ, i, b): return math.nan
    if not math.isfinite(yo) or yo < 0.0: return math.nan
    if low <= 0.0 or high <= low: return math.nan
    yl, yh = boundary(xt, k, τ, i, b)
    if yo < yl - tol or yo >= yh: return math.nan
    if abs(yo - yl) <= tol: return 0.0
    σh = min(high, adaptive(xt, k, τ))
    if σh <= low: σh = high
    if valuations.extrinsic(xt, k, τ, σh, i, b) - yo < 0.0: σh = high
    σ = newton(yo, xt, k, τ, i, b, low=low, high=σh, tol=tol, iters=iters)
    if math.isfinite(σ): return σ
    return bisection(yo, xt, k, τ, i, b, low=low, high=σh, tol=tol, iters=max(100, iters))



