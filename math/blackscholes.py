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
__all__ = ["valuations", "greeks", "volatility"]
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

@njit(cache=True, inline="always")
def boundary(xo, k, τ, σ, i, r, q):
    yl = intrinsic(xo, k, τ, i, r, q)
    yh = xo * discount(q, τ) if i == 1 else k * discount(r, τ)
    return yl, yh


@njit(cache=True, inline="always")
def delta(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    return i * discount(q, τ) * normcdf(i * zx)

@njit(cache=True, inline="always")
def gamma(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    return discount(q, τ) * normpdf(zx) / (xo * σ * math.sqrt(τ))

@njit(cache=True, inline="always")
def theta(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    fx = -xo * discount(q, τ) * normpdf(zx) * σ / (2.0 * math.sqrt(τ))
    fq = i * q * xo * discount(q, τ) * normcdf(i * zx)
    fk = -i * r * k * discount(r, τ) * normcdf(i * zk)
    return fx + fq + fk

@njit(cache=True, inline="always")
def rho(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zk = zotm(xo, k, τ, σ, r, q)
    return i * k * τ * discount(r, τ) * normcdf(i * zk)

@njit(cache=True, inline="always")
def vega(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, i, r, q)
    return xo * discount(q, τ) * normpdf(zx) * math.sqrt(τ)

@njit(cache=True, inline="always")
def vomma(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    dydσ = vega(xo, k, τ, σ, i, r, q)
    return dydσ * zx * zk / max(σ, 1e-12)

@njit(cache=True, inline="always")
def vanna(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    return - discount(q, τ) * normpdf(zx) * zk / max(σ, 1e-12)

@njit(cache=True, inline="always")
def charm(xo, k, τ, σ, i, r, q):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(σ) and σ > 0.0: return math.nan
    zx = zitm(xo, k, τ, σ, r, q)
    zk = zx - σ * math.sqrt(τ)
    fk = 2.0 * (r - q) * τ - zk * σ * math.sqrt(τ)
    fτσ = 2.0 * τ * σ * math.sqrt(τ)
    return discount(q, τ) * normpdf(zx) * fk / fτσ - i * q * discount(q, τ) * normcdf(i * zx)


@njit(cache=True, inline="always")
def adaptive(xo, k, τ):
    xk = abs(math.log(xo / k))
    τ = max(τ, 1.0 / 252.0)
    return min(math.sqrt((10.0 + 2.0 * xk) / τ), 20.0)

@njit(cache=True, inline="always")
def brenner(yo, xo, k, τ, i, r, q, /, low, high):
    yτ = intrinsic(xo, k, τ, i, r, q)
    dy = max(yo - yτ, 1e-12)
    xq = max(xo * discount(q, τ), 1e-12)
    σ = math.sqrt(2.0 * math.pi / max(τ, 1e-12)) * dy / xq
    if not math.isfinite(σ): σ = 0.2
    return min(max(σ, low), high)

@njit(cache=True)
def newton(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    σ = brenner(yo, xo, k, τ, i, r, q, low, high)
    for _ in range(iters):
        err = extrinsic(xo, k, τ, σ, i, r, q) - yo
        if not math.isfinite(err): return math.nan
        if abs(err) <= tol: return σ
        dydσ = vega(xo, k, τ, σ, i, r, q)
        if not math.isfinite(dydσ) or dydσ <= 1e-12: return math.nan
        step = err / dydσ
        limit = 0.5 * max(σ, 0.10)
        step = min(max(step, -limit), limit)
        update = σ - step
        if not math.isfinite(update): return math.nan
        if update <= low: update = 0.5 * (σ + low)
        elif update >= high: update = 0.5 * (σ + high)
        if abs(update - σ) <= 1e-10:
            err = extrinsic(xo, k, τ, σ, i, r, q) - yo
            if abs(err) <= tol: return update
            return math.nan
        σ = update
    err = extrinsic(xo, k, τ, σ, i, r, q) - yo
    if abs(err) <= tol: return σ
    return math.nan

@njit(cache=True)
def bisection(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    yl = extrinsic(xo, k, τ, low, i, r, q) - yo
    yh = extrinsic(xo, k, τ, high, i, r, q) - yo
    if not math.isfinite(yl): return math.nan
    if not math.isfinite(yh): return math.nan
    if abs(yl) == 0.0: return low
    if abs(yh) == 0.0: return high
    if yl * yh > 0.0: return math.nan
    a, h = low, high
    fa = yl
    for _ in range(iters):
        m = 0.5 * (a + h)
        fm = extrinsic(xo, k, τ, m, i, r, q) - yo
        if not math.isfinite(fm): return math.nan
        if abs(fm) <= tol: return m
        if fa * fm <= 0.0: h = m
        else: a, fa = m, fm
    m = 0.5 * (a + h)
    if abs(extrinsic(xo, k, τ, low, i, r, q) - yo) <= tol: return m
    return math.nan

@njit(cache=True)
def implied(yo, xo, k, τ, i, r, q, /, low, high, tol, iters):
    if not valid(xo, k, τ, i, r, q): return math.nan
    if not math.isfinite(yo) or yo < 0.0: return math.nan
    if low <= 0.0 or high <= low: return math.nan
    yl, yh = boundary(xo, k, τ, None, i, r, q)
    if yo < yl - tol or yo > yh + tol: return math.nan
    if abs(yo - yl) <= tol: return 0.0
    σh = min(high, adaptive(xo, k, τ))
    if σh <= low: σh = high
    if extrinsic(xo, k, τ, σh, i, r, q) - yo < 0.0: σh = high
    σ = newton(yo, xo, k, τ, i, r, q, low=low, high=σh, tol=tol, iters=iters)
    if math.isfinite(σ): return σ
    return bisection(yo, xo, k, τ, i, r, q, low=low, high=σh, tol=tol, iters=max(100, iters))


valuations = SimpleNamespace(intrinsic=intrinsic, extrinsic=extrinsic)
greeks = SimpleNamespace(delta=delta, gamma=gamma, theta=theta, rho=rho, vega=vega, vomma=vomma, vanna=vanna, charm=charm)
volatility = SimpleNamespace(implied=implied)



