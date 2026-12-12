# -*- coding: utf-8 -*-
"""
Created on Thurs Dec 10 2026
@name:   Option BlackScholes Objects
@author: Jack Kirby Cook
@file:   options/math/blackscholes.py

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
def valid(xo, k, τ, σ, i, r, q):
    finite = (math.isfinite(xo) and math.isfinite(k) and math.isfinite(τ) and math.isfinite(σ) and math.isfinite(r) and math.isfinite(q))
    positive = (xo > 0.0 and k > 0.0 and τ > 0.0 and σ > 0.0 and r >= 0.0 and q >= 0.0)
    option = (i == 1 or i == -1)
    return finite and positive and option


@njit(cache=True, inline="always")
def zitm(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    return (math.log(xo / k) + (r - q + 0.5 * σ * σ) * τ) / σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def zotm(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    return zitm(xo, k, τ, σ, i, r, q) - σ * math.sqrt(τ)

@njit(cache=True, inline="always")
def intrinsic(xo, k, τ, σ, i, r, q):
    return max(0.0, i * xo * discount(q, τ) - i * k * discount(r, τ))

@njit(cache=True, inline="always")
def extrinsic(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    if σ == 0.0: return intrinsic(xo, k, τ, σ, i, r, q)
    zx = zitm(xo, k, τ, σ, i, r, q)
    zk = zx - σ * math.sqrt(τ)
    return i * (xo * discount(q, τ) * normcdf(i * zx) - k * discount(r, τ) * normcdf(i * zk))

@njit(cache=True, inline="always")
def boundary(xo, k, τ, σ, i, r, q):
    yl = intrinsic(xo, k, τ, σ, i, r, q)
    yh = xo * discount(q, τ) if i == 1 else k * discount(r, τ)
    return yl, yh


@njit(cache=True, inline="always")
def delta(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    return i * discount(q, τ) * normcdf(i * zx)

@njit(cache=True, inline="always")
def gamma(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    return discount(q, τ) * normpdf(zx) / (xo * σ * math.sqrt(τ))

@njit(cache=True, inline="always")
def theta(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    fx = -xo * discount(q, τ) * normpdf(zx) * σ / (2.0 * math.sqrt(τ))
    fq = i * q * xo * discount(q, τ) * normcdf(i * zx)
    fk = -i * r * k * discount(r, τ) * normcdf(i * zk)
    return fx + fq + fk

@njit(cache=True, inline="always")
def rho(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zk = zotm(xo, k, τ, σ, r, q)
    return i * k * τ * discount(r, τ) * normcdf(i * zk)

@njit(cache=True, inline="always")
def vega(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, i, r, q)
    return xo * discount(q, τ) * normpdf(zx) * math.sqrt(τ)

@njit(cache=True, inline="always")
def vomma(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    dydσ = vega(xo, k, τ, σ, i, r, q)
    return dydσ * zx * zk / max(σ, 1e-12)

@njit(cache=True, inline="always")
def vanna(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    return - discount(q, τ) * normpdf(zx) * zk / max(σ, 1e-12)

@njit(cache=True, inline="always")
def charm(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, σ, i, r, q): return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    fk = 2.0 * (r - q) * τ - zk * σ * math.sqrt(τ)
    fτσ = 2.0 * τ * σ * math.sqrt(τ)
    return discount(q, τ) * normpdf(zx) * fk / fτσ - i * q * discount(q, τ) * normcdf(i * zx)


valuations = SimpleNamespace(intrinsic=intrinsic, extrinsic=extrinsic)
greeks = SimpleNamespace(delta=delta, gamma=gamma, theta=theta, rho=rho, vega=vega, vomma=vomma, vanna=vanna, charm=charm)

