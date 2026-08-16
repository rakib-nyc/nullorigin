"""
Acoustic watermark neutralization.

AudioSeal and SynthID-Audio embed below the psychoacoustic masking threshold:
narrow-band phase modulation and low-amplitude spectral additions that a
listener cannot hear but a matched detector can integrate over time. Both
depend on the *phase* relationship surviving intact, so randomizing phase in
bands above the speech fundamental disrupts detection while leaving the
magnitude spectrum — which is what perceived timbre follows — unchanged.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import os

import numpy as np

try:
    from scipy.io import wavfile
except ImportError:  # scipy is a declared dependency; degrade if absent
    wavfile = None


def _read_wav(audio_bytes: bytes):
    return wavfile.read(io.BytesIO(audio_bytes))


# Below this many samples there is no meaningful spectrum to perturb.
_MIN_FFT_SAMPLES = 8


def _phase_randomize(
    channel: np.ndarray,
    samplerate: int,
    low_cut_hz: float,
    max_shift_rad: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Randomize phase above `low_cut_hz`, preserving magnitude and length."""
    n = len(channel)
    if n < _MIN_FFT_SAMPLES:
        return channel
    spectrum = np.fft.rfft(channel)
    freqs = np.fft.rfftfreq(n, d=1.0 / samplerate)

    phase_noise = rng.uniform(-max_shift_rad, max_shift_rad, size=spectrum.shape)
    # Below the cut, phase relationships carry intelligibility and stereo image.
    phase_noise[freqs < low_cut_hz] = 0.0
    # DC and Nyquist must stay real for the inverse transform to be exact.
    phase_noise[0] = 0.0
    if n % 2 == 0 and len(phase_noise) > 1:
        phase_noise[-1] = 0.0

    return np.fft.irfft(spectrum * np.exp(1j * phase_noise), n=n)


def _notch_shift(
    channel: np.ndarray, samplerate: int, rng: np.random.Generator, bands: int = 3
) -> np.ndarray:
    """Attenuate a few narrow non-critical bands to break band-keyed payloads."""
    n = len(channel)
    if n < _MIN_FFT_SAMPLES:
        return channel
    spectrum = np.fft.rfft(channel)
    freqs = np.fft.rfftfreq(n, d=1.0 / samplerate)
    nyquist = samplerate / 2.0

    for _ in range(bands):
        # Sit the notches high, where speech and music carry little energy.
        center = rng.uniform(nyquist * 0.55, nyquist * 0.92)
        width = max(20.0, nyquist * 0.01)
        mask = np.abs(freqs - center) < width
        spectrum[mask] *= 0.35

    return np.fft.irfft(spectrum, n=n)


def disrupt_audio_watermarks(
    audio: bytes | str | os.PathLike,
    low_cut_hz: float = 800.0,
    max_shift_rad: float = 0.25,
    dither_lsb: float = 0.5,
    notch_bands: int = 3,
    seed: int | None = None,
) -> bytes:
    """Sanitize a WAV payload given either raw bytes or a filesystem path.

    Returns the processed WAV bytes. On unreadable input the original bytes are
    returned unchanged rather than raising, so the proxy never destroys a
    payload it could not parse.
    """
    if isinstance(audio, (str, os.PathLike)):
        with open(audio, "rb") as handle:
            audio_bytes = handle.read()
    else:
        audio_bytes = audio

    if not audio_bytes:
        return b""

    rng = np.random.default_rng(seed)

    if wavfile is None:
        try:
            arr = np.frombuffer(audio_bytes, dtype=np.int16).copy()
            noise = rng.normal(0, dither_lsb, arr.shape)
            return np.clip(arr + noise, -32768, 32767).astype(np.int16).tobytes()
        except ValueError:
            return audio_bytes

    try:
        samplerate, data = _read_wav(audio_bytes)
    except (ValueError, EOFError):
        return audio_bytes

    if data.size == 0:
        # Header-only WAV: nothing to perturb, and every transform below is
        # undefined on an empty array. Return it untouched.
        return audio_bytes

    orig_dtype = data.dtype
    data_float = data.astype(np.float64)

    if data_float.ndim == 2:
        for ch in range(data_float.shape[1]):
            channel = _phase_randomize(
                data_float[:, ch], samplerate, low_cut_hz, max_shift_rad, rng
            )
            if notch_bands:
                channel = _notch_shift(channel, samplerate, rng, notch_bands)
            data_float[:, ch] = channel
    else:
        data_float = _phase_randomize(data_float, samplerate, low_cut_hz, max_shift_rad, rng)
        if notch_bands:
            data_float = _notch_shift(data_float, samplerate, rng, notch_bands)

    # Dither scaled to the format's least-significant bit, not a fixed constant.
    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        data_float = data_float + rng.normal(0, dither_lsb, data_float.shape)
        data_out = np.clip(np.rint(data_float), info.min, info.max).astype(orig_dtype)
    else:
        data_float = data_float + rng.normal(0, dither_lsb / 32768.0, data_float.shape)
        data_out = np.clip(data_float, -1.0, 1.0).astype(orig_dtype)

    out_io = io.BytesIO()
    wavfile.write(out_io, samplerate, data_out)
    return out_io.getvalue()


def audio_snr_db(original: bytes, processed: bytes) -> float | None:
    """Signal-to-noise ratio in dB between two WAV payloads, for benchmarking."""
    if wavfile is None:
        return None
    try:
        _, a = _read_wav(original)
        _, b = _read_wav(processed)
    except (ValueError, EOFError):
        return None
    if a.shape != b.shape:
        return None
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    noise_power = np.mean((a - b) ** 2)
    if noise_power == 0:
        return float("inf")
    signal_power = np.mean(a**2)
    if signal_power == 0:
        return None
    return float(10.0 * np.log10(signal_power / noise_power))
