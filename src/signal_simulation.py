"""Generate reproducible synthetic RF captures, images, and spectral features."""
import numpy as np
from scipy import ndimage

CLASSES = ["Noise only", "Wi-Fi only", "Bluetooth only", "Wi-Fi + Bluetooth"]
FLAGS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)


def wifi_signal(rng, n, fs):
    """802.11-like OFDM: 64 FFT bins, 52 active, 16-sample cyclic prefix."""
    # At 20 MS/s, 80 samples = 4 microseconds.
    length = int(rng.uniform(100e-6, 1e-3) * fs)
    start = int(rng.integers(0, n - length + 1))
    symbols = int(np.ceil(length / 80))
    bins = np.r_[np.arange(-26, 0), np.arange(1, 27)] % 64
    spectrum = np.zeros((symbols, 64), dtype=np.complex64)
    levels = [-1, 1] if rng.random() < 0.5 else [-3, -1, 1, 3]
    spectrum[:, bins] = rng.choice(levels, (symbols, 52)) + 1j * rng.choice(levels, (symbols, 52))
    wave = np.fft.ifft(spectrum, axis=1)
    wave = np.concatenate((wave[:, -16:], wave), axis=1).ravel()[:length]
    out = np.zeros(n, dtype=np.complex64)
    out[start:start+length] = wave
    return out, np.arange(start, start+length)


def bluetooth_signal(rng, n, fs):
    """Bluetooth-like 1-Msym/s GFSK, BT=.5, h=.32, 625-us frequency hops."""
    sps = int(fs / 1e6)
    slot = int(625e-6 * fs)
    # Continuous FSK phase within the capture, with random slot alignment.
    bits = rng.choice([-1.0, 1.0], int(np.ceil(n/sps)) + 1)
    nrz = np.repeat(bits, sps)[:n]
    # Gaussian low-pass approximation: BT=0.5, 3-dB bandwidth convention.
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * 0.5) * sps
    shaped = ndimage.gaussian_filter1d(nrz, sigma=sigma, mode="nearest")
    offset = int(rng.integers(0, slot))
    offsets = (np.arange(n) + offset) // slot
    # Keep hops inside the Wi-Fi occupied band, avoiding edge truncation.
    hops = rng.choice(np.arange(-7, 8) * 1e6, int(offsets.max()) + 1)
    inst_freq = hops[offsets] + 0.32 * 1e6 / 2 * shaped
    phase = 2*np.pi*np.cumsum(inst_freq, dtype=np.float64)/fs
    out = np.exp(1j*phase).astype(np.complex64)
    # Short slot-boundary guard gaps; captures remain mostly active.
    slot_position = (np.arange(n) + offset) % slot
    active = (slot_position > 200) & (slot_position < slot-200)
    out[~active] = 0
    return out, np.flatnonzero(active)


def impair_and_scale(x, active, target_power, rng, fs):
    """Apply random phase/CFO and set mean ACTIVE-phase power explicitly."""
    cfo = rng.uniform(-100e3, 100e3)
    phase = rng.uniform(-np.pi, np.pi)
    x = x * np.exp(1j*(2*np.pi*cfo*np.arange(len(x))/fs + phase))
    power = np.mean(np.abs(x[active])**2)
    return (x * np.sqrt(target_power/max(power, 1e-15))).astype(np.complex64)


def simulate(seed, split_id, sample_id, cls, snr_db, sir_db, cfg):
    """SNR = sum of constituent active powers / noise power;
    SIR = active Wi-Fi power / active Bluetooth power (overlap only).
    Noise always has expected complex power 1, including noise-only examples.
    This is not a full PHY implementation or calibrated hardware dataset.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, split_id, sample_id]))
    fs = cfg["sample_rate"]
    n = int(fs * cfg["duration_ms"] / 1000)
    total_signal_power = 10.0**(snr_db/10)
    if cls == 3:
        ratio = 10.0**(sir_db/10)
        pw, pb = total_signal_power*ratio/(1+ratio), total_signal_power/(1+ratio)
    else:
        pw = total_signal_power if cls == 1 else 0
        pb = total_signal_power if cls == 2 else 0
    noise = ((rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2)).astype(np.complex64)
    x = noise.copy()
    if pw:
        w, idx = wifi_signal(rng, n, fs)
        x += impair_and_scale(w, idx, pw, rng, fs)
    if pb:
        b, idx = bluetooth_signal(rng, n, fs)
        x += impair_and_scale(b, idx, pb, rng, fs)
    return x


