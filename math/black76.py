# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   Option Black76 Objects
@author: Jack Kirby Cook
@file:   options/math/black76.py

"""

import math
from numba import njit
from types import SimpleNamespace

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["valuations", "greeks"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True, inline="always")
def normcdf(z): return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

@njit(cache=True, inline="always")
def normpdf(z): return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

@njit(cache=True, inline="always")
def discount(ρ, τ): return math.exp(-ρ * τ)


@njit(cache=True, inline="always")
def valid(xt, k, τ, σ, i, b):
    finite = (math.isfinite(xt) and math.isfinite(k) and math.isfinite(τ) and math.isfinite(σ) and math.isfinite(b))
    positive = (xt > 0.0 and k > 0.0 and τ > 0.0 and σ > 0.0 and b >= 0.0)
    option = (i == 1 or i == -1)
    return finite and positive and option


@njit(cache=True, inline="always")
def zitm(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, σ, i, b): return math.nan
    return (math.log(xt / k) + 0.5 * σ * σ * τ) / σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def zotm(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, σ, i, b): return math.nan
    return zitm(xt, k, τ, σ) - σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def intrinsic(xt, k, τ, σ, i, b):
    return b * max(0.0, i * (xt - k))

@njit(cache=True, inline="always")
def extrinsic(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, σ, i, b): return math.nan
    if σ == 0.0: return intrinsic(xt, k, τ, σ, i, b)
    zx = zitm(xt, k, τ, σ, i, b)
    zk = zx - σ * math.sqrt(τ)
    return i * b * (xt * normcdf(i * zx) - k * normcdf(i * zk))

@njit(cache=True, inline="always")
def boundary(xt, k, τ, σ, i, b):
    yl = intrinsic(xt, k, τ, σ, i, b)
    yh = b * xt if i == 1 else b * k
    return yl, yh


@njit(cache=True, inline="always")
def vega(xt, k, τ, σ, i, b):
    if not valid(xt, k, τ, σ, i, b): return math.nan
    zx = zitm(xt, k, τ, σ, i, b)
    return b * xt * normpdf(zx) * math.sqrt(τ)


valuations = SimpleNamespace(intrinsic=intrinsic, extrinsic=extrinsic)
greeks = SimpleNamespace(vega=vega)

