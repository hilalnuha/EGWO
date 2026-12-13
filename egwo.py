"""Minimal Enhanced Grey Wolf Optimizer (EGWO).

Sama seperti GWO standar, kecuali parameter a turun secara non-linear:
    a = 2 * cos(pi * t / (2 * T))        (GWO standar: a = 2 - 2 * t / T)
Mendukung minimasi (mode="min") dan maksimasi (mode="max").

Sitasi:
    M. N. Fauzan, R. Munadi, S. Sumaryo, and H. H. Nuha, "Enhanced Grey Wolf
    Optimization for Efficient Transmission Power Optimization in Wireless
    Sensor Network," Applied System Innovation, vol. 8, no. 2, p. 36, 2025.
    https://doi.org/10.3390/asi8020036
"""
import numpy as np


def egwo(func, lb, ub, n=30, iters=500, mode="min", seed=None):
    """Optimasi func(x) pada batas [lb, ub].

    func  : fungsi objektif, menerima vektor 1-D, mengembalikan skalar
    lb,ub : batas bawah/atas (skalar atau vektor berdimensi sama)
    mode  : "min" untuk minimasi, "max" untuk maksimasi
    return: (posisi terbaik, nilai terbaik, kurva konvergensi)
    """
    if mode not in ("min", "max"):
        raise ValueError('mode harus "min" atau "max"')
    sign = 1.0 if mode == "min" else -1.0          # maksimasi = minimasi dari -f
    rng = np.random.default_rng(seed)
    lb, ub = np.broadcast_arrays(np.asarray(lb, float), np.asarray(ub, float))
    dim = lb.size

    wolves = lb + (ub - lb) * rng.random((n, dim))
    leaders = np.zeros((3, dim))                   # alpha, beta, delta
    scores = np.full(3, np.inf)
    curve = np.empty(iters + 1)

    for t in range(iters + 1):
        # Evaluasi, lalu simpan tiga solusi terbaik sejauh ini
        fit = sign * np.array([func(w) for w in wolves])
        fit = np.where(np.isnan(fit), np.inf, fit)
        pool_x = np.vstack([leaders, wolves])
        pool_f = np.concatenate([scores, fit])
        top = np.argsort(pool_f, kind="stable")[:3]
        leaders, scores = pool_x[top].copy(), pool_f[top].copy()
        curve[t] = sign * scores[0]
        if t == iters:
            break

        # Perbarui posisi: rata-rata tarikan menuju alpha, beta, delta
        a = 2 * np.cos(np.pi * t / (2 * iters))    # inti EGWO
        new = np.zeros_like(wolves)
        for leader in leaders:
            A = a * (2 * rng.random((n, dim)) - 1)
            C = 2 * rng.random((n, dim))
            new += leader - A * np.abs(C * leader - wolves)
        wolves = np.clip(new / 3, lb, ub)

    return leaders[0], sign * scores[0], curve


if __name__ == "__main__":
    # Minimasi: fungsi sphere, optimum 0 di x = 0
    x, f, _ = egwo(lambda x: np.sum(x**2), -10, [10] * 5, mode="min", seed=1)
    print("min :", f, x.round(4))

    # Maksimasi: puncak 5 di x = 2
    x, f, _ = egwo(lambda x: 5 - np.sum((x - 2) ** 2), -10, [10] * 5, mode="max", seed=1)
    print("max :", f, x.round(4))
