"""v6 family S: spectra helpers (zonal-wavenumber power on latitude bands; temporal periodograms).

Zonal spectrum: for each latitude row x(lon) with N = 240 points, F_k = rfft(x)/N, P_k = |F_k|^2 with the one-sided doubling
(k = 1..N/2-1 doubled; k = 0 and the Nyquist k = N/2 not doubled), so that sum_k P_k = mean_lon(x^2) EXACTLY (Parseval, raw field
including the zonal mean k = 0). Band spectrum = cos(lat)-weighted mean of P_k(lat) over the band's latitude rows; the 'global' band
over all 121 rows (incl. poles, weight cos lat = 0 at the poles) -> sum_k P_k = cos-lat weighted mean of x^2 over the sphere.
Temporal spectrum: one-sided periodogram of a series of n days, detrend (mean or linear) + optional Hann taper, normalised so
that sum_f S_f = (1/n) sum_t (x_t - trend_t)^2 for the rectangular taper (Parseval exactly; Hann: divided by mean(w^2), unbiased PSD estimate)."""
import numpy as np

LAT = np.linspace(-90.0, 90.0, 121)
BANDS = {'global': (-90, 90), 'NH30-60': (30, 60), 'SH30-60': (-60, -30), 'TR15': (-15, 15)}   # S, N edges (inclusive)
BAND_NAMES = list(BANDS)
COSW = np.cos(np.deg2rad(LAT))


def zonal_power(x):
    """x [..., nlat, 240] float -> P [..., nlat, 121] (sum over k = mean over lon of x^2)."""
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    P = np.abs(np.fft.rfft(x, axis=-1) / n) ** 2
    P[..., 1:n // 2] *= 2.0
    return P


def band_weights():
    W = np.zeros((len(BANDS), len(LAT)))
    for i, (s, nn) in enumerate(BANDS.values()):
        m = (LAT >= s - 1e-9) & (LAT <= nn + 1e-9)
        W[i, m] = COSW[m]
        W[i] /= W[i].sum()
    return W


W_BAND = band_weights()


def band_spectra(x):
    """x [..., 121, 240] -> [..., nbands, 121 k]"""
    P = zonal_power(x)
    return np.einsum('bl,...lk->...bk', W_BAND, P)


def band_variance(x):
    """cos-lat weighted mean of x^2 over each band, [..., nbands] (Parseval reference)."""
    x = np.asarray(x, np.float64)
    return np.einsum('bl,...l->...b', W_BAND, (x ** 2).mean(-1))


def periodogram(x, detrend='linear', taper='hann'):
    """x [..., n] -> (freq cycles/day [n//2+1], S [..., n//2+1]); NaN not allowed."""
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    t = np.arange(n, dtype=np.float64)
    if detrend == 'linear':
        tc = t - t.mean()
        b = (x * tc).sum(-1, keepdims=True) / (tc ** 2).sum()
        x = x - x.mean(-1, keepdims=True) - b * tc
    elif detrend == 'mean':
        x = x - x.mean(-1, keepdims=True)
    w = np.hanning(n) if taper == 'hann' else np.ones(n)
    xw = x * w
    F = np.fft.rfft(xw, axis=-1) / n
    S = np.abs(F) ** 2
    if n % 2 == 0:
        S[..., 1:n // 2] *= 2.0
    else:
        S[..., 1:] *= 2.0
    S = S / np.mean(w ** 2)
    return np.fft.rfftfreq(n, 1.0), S


def tropical_mean(x):
    """x [..., 121, 240] -> cos-lat weighted 15S-15N mean over lat and lon [...]"""
    m = (LAT >= -15 - 1e-9) & (LAT <= 15 + 1e-9)
    w = COSW[m] / COSW[m].sum()
    return np.einsum('l,...l->...', w, np.asarray(x, np.float64)[..., m, :].mean(-1))
