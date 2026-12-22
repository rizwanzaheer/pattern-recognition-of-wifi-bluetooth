"""Spectrogram conversion, resizing, normalization and classical spectral features."""
import numpy as np
from scipy import signal, ndimage

def spectrogram_and_features(x, cfg):
    """STFT -> log-power -> fixed clipping -> resize -> [0,1] (stored uint8).
    Use the original capture for Welch PSD and temporal baseline features.
    """
    fs, nfft = cfg["sample_rate"], cfg["stft_size"]
    f, t, z = signal.stft(x, fs=fs, window="hann", nperseg=nfft,
                          noverlap=cfg["stft_overlap"], nfft=nfft,
                          return_onesided=False, boundary=None, padded=False)
    z = np.fft.fftshift(z, axes=0)
    # STFT has coherent-gain normalization. Multiply by 2*N/3 so complex
    # white noise power 1 corresponds approximately to mean bin power 1.
    p = np.abs(z)**2 * (2*nfft/3)
    db = 10*np.log10(p + 1e-12)
    im = np.clip((db-cfg["db_min"])/(cfg["db_max"]-cfg["db_min"]), 0, 1)
    size = cfg["image_size"]
    im = ndimage.zoom(im, (size/im.shape[0], size/im.shape[1]), order=1, prefilter=False)
    im = np.rint(im*255).astype(np.uint8)
    assert im.shape == (size, size)
    f, psd = signal.welch(x, fs=fs, nperseg=nfft, return_onesided=False)
    f, psd = np.fft.fftshift(f)/1e6, np.fft.fftshift(psd).astype(np.float64)
    weight = psd / max(psd.sum(), 1e-30)
    cdf = np.cumsum(weight)
    lo, hi = np.searchsorted(cdf, [0.005, .995]).clip(0, len(f)-1)
    center = np.sum(f*weight)
    spread = np.sqrt(np.sum((f-center)**2*weight))
    flat = np.exp(np.mean(np.log(psd+1e-30)))/(psd.mean()+1e-30)
    kurt = np.sum((f-center)**4*weight)/(spread**4+1e-12)
    peak, props = signal.find_peaks(psd, prominence=psd.mean())
    prom = props["prominences"]
    width = signal.peak_widths(psd, [peak[np.argmax(psd[peak])]])[0][0] if len(peak) else 0
    bands = [a.sum() for a in np.array_split(weight, 16)]
    frames = p.mean(axis=0)
    # Relative burst detection, with a fixed noise-aware floor.
    active = frames > max(1.5, float(np.median(frames))*1.8)
    changes = np.diff(np.r_[False, active, False].astype(int))
    lengths = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
    strongest = np.argmax(p, axis=0)
    jumps = np.abs(np.diff(strongest))
    time_band_variance = [float(a.mean(axis=0).var()) for a in np.array_split(p, 16, axis=0)]
    feats = [f[hi]-f[lo], center, spread, flat, kurt, len(peak),
             prom.max()/max(psd.mean(),1e-30) if len(prom) else 0,
             psd.max()/max(psd.mean(),1e-30), width,
             np.log10(np.mean(np.abs(x)**2)+1e-12), active.mean(),
             lengths.mean() if len(lengths) else 0,
             frames.var(), np.mean(jumps > 3), jumps.mean(), *bands, *time_band_variance]
    return im, np.asarray(feats, dtype=np.float32)


