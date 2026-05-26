import numpy as np


def norm_pdf(x):
    return 1 / np.sqrt(2 * np.pi) * np.exp(-0.5 * x**2)


def norm_cdf(x):
    # Аппроксимация Abramowitz & Stegun (погрешность < 1e-7)
    p = 0.2316419
    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429
    sign = np.where(x >= 0, 1, -1)
    x_abs = np.abs(x)
    t = 1 / (1 + p * x_abs)
    phi = norm_pdf(x_abs)
    cdf = 1 - phi * (b1*t + b2*t**2 + b3*t**3 + b4*t**4 + b5*t**5)
    return np.where(x >= 0, cdf, 1 - cdf)


def pairwise_sqeuclidean(X, Y=None):
    if Y is None:
        Y = X
    X_norm = np.sum(X**2, axis=1).reshape(-1, 1)
    Y_norm = np.sum(Y**2, axis=1).reshape(1, -1)
    dot = X @ Y.T
    return np.maximum(X_norm + Y_norm - 2 * dot, 0)


def acf(x, nlags=40, unbiased=False):
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    var = np.mean(x**2)
    if var == 0:
        return np.zeros(nlags + 1)
    acf_vals = np.zeros(nlags + 1)
    acf_vals[0] = 1.0
    for k in range(1, nlags + 1):
        if k >= n:
            break
        cov = np.sum(x[:-k] * x[k:])
        cov /= (n - k) if unbiased else n
        acf_vals[k] = cov / var
    return acf_vals


def pacf(x, nlags=40):
    acf_vals = acf(x, nlags=nlags, unbiased=True)
    pacf_vals = np.zeros(nlags + 1)
    pacf_vals[0] = 1.0
    if nlags >= 1:
        pacf_vals[1] = acf_vals[1]
    phi = np.zeros(nlags + 1)
    phi[1] = acf_vals[1]
    for k in range(2, nlags + 1):
        num = acf_vals[k] - np.sum(phi[1:k] * acf_vals[k-1:0:-1])
        denom = 1 - np.sum(phi[1:k] * acf_vals[1:k])
        pacf_vals[k] = num / denom if denom != 0 else 0
        new_phi = np.zeros(nlags + 1)
        new_phi[k] = pacf_vals[k]
        for j in range(1, k):
            new_phi[j] = phi[j] - pacf_vals[k] * phi[k - j]
        phi = new_phi
    return pacf_vals