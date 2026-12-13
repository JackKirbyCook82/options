# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   BlackScholes Option Greek Objects
@author: Jack Kirby Cook
@file:   options/greeks/blackscholes.py

"""

import math
from numba import njit

import options.valuations.blackscholes as valuations

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = []
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


@njit(cache=True, inline="always")
def delta(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, r, q)
    return i * valuations.discount(q, τ) * valuations.normcdf(i * zx)

@njit(cache=True, inline="always")
def gamma(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, r, q)
    return valuations.discount(q, τ) * valuations.normpdf(zx) / (xo * σ * math.sqrt(τ))

@njit(cache=True, inline="always")
def theta(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    fx = -xo * valuations.discount(q, τ) * valuations.normpdf(zx) * σ / (2.0 * math.sqrt(τ))
    fq = i * q * xo * valuations.discount(q, τ) * valuations.normcdf(i * zx)
    fk = -i * r * k * valuations.discount(r, τ) * valuations.normcdf(i * zk)
    return fx + fq + fk

@njit(cache=True, inline="always")
def rho(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zk = valuations.zotm(xo, k, τ, σ, r, q)
    return i * k * τ * valuations.discount(r, τ) * valuations.normcdf(i * zk)

@njit(cache=True, inline="always")
def vega(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, i, r, q)
    return xo * valuations.discount(q, τ) * valuations.normpdf(zx) * math.sqrt(τ)

@njit(cache=True, inline="always")
def vomma(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    dydσ = vega(xo, k, τ, σ, i, r, q)
    return dydσ * zx * zk / max(σ, 1e-12)

@njit(cache=True, inline="always")
def vanna(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    return - valuations.discount(q, τ) * valuations.normpdf(zx) * zk / max(σ, 1e-12)

@njit(cache=True, inline="always")
def charm(xo, k, τ, σ, i, r, q):
    if not valuations.valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = valuations.zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    fk = 2.0 * (r - q) * τ - zk * σ * math.sqrt(τ)
    fτσ = 2.0 * τ * σ * math.sqrt(τ)
    return valuations.discount(q, τ) * valuations.normpdf(zx) * fk / fτσ - i * q * valuations.discount(q, τ) * valuations.normcdf(i * zx)



