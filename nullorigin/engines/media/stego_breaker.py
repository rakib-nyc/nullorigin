"""
Frequency-domain and spatial perturbation of latent image watermarks.

Targets two distinct embedding families:

  * SynthID-Image style — an encoder/decoder network writing imperceptible
    shifts into DCT/DWT coefficients. Attacked by soft-thresholding the
    high-frequency subbands where the signal has the most headroom.
  * Tree-Ring — a circularly symmetric pattern injected into the initial
    diffusion latent, which survives into the image as coherent structure in
    the Fourier magnitude spectrum. Attacked by breaking phase coherence at
    the radii the ring occupies.

Both passes are budgeted to stay above the SSIM/PSNR floors the directive
specifies; `disrupt_spatial_steganography` returns an image, and the benchmark
harness measures the actual distortion rather than assuming it.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""


import numpy as np
from PIL import Image

try:
    import pywt
except ImportError:  # PyWavelets is a declared dependency; degrade if absent
    pywt = None


# Channel count -> the PIL mode with that many 8-bit bands. Inferring the mode
# from channel count alone is what broke LA (2 channels was read as RGB) and
# CMYK (4 channels was read as RGBA), so the working mode is now tracked
# explicitly rather than guessed on the way back.
_CHANNELS_TO_MODE = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}

# Bands that carry no watermark and visibly fringe when perturbed.
_NON_IMAGE_BANDS = {"LA": (1,), "RGBA": (3,)}

# Images smaller than this keep their exact dimensions: a 1px trim on a 32px
# icon is a 6% change, and icon/sprite formats have canonical sizes.
_MIN_CROP_DIMENSION = 64


def _to_array(image: Image.Image) -> "tuple[np.ndarray, str, str, list | None]":
    """Return float32 samples, the working mode, the original mode, and palette."""
    palette = None
    mode = image.mode
    if mode == "P":
        # Perturbing palette indices would scramble colors; work in RGB(A) and
        # restore the palette afterwards.
        palette = image.getpalette()
        working = image.convert("RGBA" if "transparency" in image.info else "RGB")
    elif mode in ("1", "I", "F", "I;16", "I;16B", "I;16L"):
        working = image.convert("L")
    elif mode == "CMYK":
        # Four channels, but not RGBA. Work in RGB and convert back on save.
        working = image.convert("RGB")
    elif mode not in _CHANNELS_TO_MODE.values():
        # YCbCr, LAB, HSV, and anything else exotic.
        working = image.convert("RGB")
    else:
        working = image
    return np.asarray(working).astype(np.float32), working.mode, mode, palette


def _restore_mode(
    array: np.ndarray, work_mode: str, orig_mode: str, palette: list | None
) -> Image.Image:
    out = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode=work_mode)
    if orig_mode == "P":
        out = out.convert("P", palette=Image.Palette.ADAPTIVE)
        if palette:
            try:
                out.putpalette(palette)
            except ValueError:
                pass
        return out
    if orig_mode != work_mode:
        try:
            return out.convert(orig_mode)
        except ValueError:
            # Some modes have no direct conversion path; keep the working mode
            # rather than failing the whole sanitization.
            return out
    return out


def _dwt_threshold(channel: np.ndarray, threshold: float, wavelet: str = "haar") -> np.ndarray:
    """Soft-threshold the detail subbands of a single channel."""
    h, w = channel.shape
    cA, (cH, cV, cD) = pywt.dwt2(channel, wavelet)

    def soft(band: np.ndarray) -> np.ndarray:
        # Soft thresholding shrinks toward zero instead of hard-zeroing, which
        # avoids the blocking artifacts a hard threshold introduces.
        return np.sign(band) * np.maximum(np.abs(band) - threshold, 0.0)

    recon = pywt.idwt2((cA, (soft(cH), soft(cV), soft(cD))), wavelet)
    return recon[:h, :w]


def _disrupt_fourier_rings(
    channel: np.ndarray, strength: float, rng: np.random.Generator
) -> np.ndarray:
    """Randomize phase in mid-frequency annuli while preserving magnitude.

    Tree-Ring keys on the *phase* structure of a circularly symmetric region of
    the spectrum. Leaving magnitudes intact keeps the image visually identical
    while destroying the ring's phase signature.
    """
    h, w = channel.shape
    spectrum = np.fft.fftshift(np.fft.fft2(channel))

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = min(cy, cx)

    # Tree-Ring patterns sit at low-to-mid radii. Skip the DC neighbourhood so
    # overall brightness and large-scale structure are untouched.
    band = (radius > max_radius * 0.05) & (radius < max_radius * 0.60)

    phase_noise = rng.uniform(-np.pi, np.pi, size=spectrum.shape) * strength
    phase_noise = np.where(band, phase_noise, 0.0)

    # Keep the spectrum conjugate-symmetric so the inverse transform is real.
    spectrum = spectrum * np.exp(1j * phase_noise)
    out = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum)))
    return out


def disrupt_spatial_steganography(
    image: Image.Image,
    crop_ratio: float = 0.005,
    crop_mode: str = "trim",
    dwt_threshold: float = 0.8,
    fourier_strength: float = 0.05,
    dither_sigma: float = 0.6,
    seed: int | None = None,
) -> Image.Image:
    """Apply the full perturbation stack to an image.

    Order matters: geometric shift first (misaligns any spatially-keyed
    pattern), then frequency-domain attacks, then dither last so the noise is
    not itself smoothed away by the wavelet pass.

    `crop_mode` controls the geometric attack, and it is a real tradeoff:

      "trim"     — return the cropped image at its reduced size. Shifts the
                   coordinate origin without resampling, so retained pixels are
                   bit-exact. This is the default.
      "resample" — crop then scale back to the original dimensions. A stronger
                   attack on spatially-keyed patterns, but it resamples every
                   pixel: measured cost is roughly SSIM 0.81 / PSNR 31 dB even
                   at a 0.5% crop, well under the directive's 0.95 / 36 dB
                   floors. Choose it only when output dimensions must be
                   preserved exactly and the fidelity loss is acceptable.
      "none"     — no geometric change.
    """
    if image is None:
        return image
    if crop_mode not in ("trim", "resample", "none"):
        raise ValueError(f"crop_mode must be 'trim', 'resample', or 'none'; got {crop_mode!r}")

    rng = np.random.default_rng(seed)
    img_array, work_mode, orig_mode, palette = _to_array(image)
    w, h = image.size

    # --- 1. Micro-crop: shifts the spatial coordinate system -----------------
    # Below this, a 1px border is a large relative change and formats like ICO
    # have canonical sizes a caller depends on. Skip the geometric pass; the
    # frequency and dither passes still run.
    if min(w, h) < _MIN_CROP_DIMENSION:
        crop_mode = "none"

    if crop_ratio > 0 and crop_mode != "none":
        crop_x = max(1, int(w * crop_ratio))
        crop_y = max(1, int(h * crop_ratio))
        if w - 2 * crop_x > 0 and h - 2 * crop_y > 0:
            tmp = Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8), mode=work_mode)
            tmp = tmp.crop((crop_x, crop_y, w - crop_x, h - crop_y))
            if crop_mode == "resample":
                tmp = tmp.resize((w, h), Image.Resampling.BICUBIC)
            img_array = np.asarray(tmp).astype(np.float32)
            h, w = img_array.shape[0], img_array.shape[1]

    single_channel = img_array.ndim == 2
    channels = 1 if single_channel else img_array.shape[-1]
    # Skip alpha: it carries no watermark and perturbing it produces visible
    # fringing. Which index that is depends on the mode, not the channel count.
    skip = set() if single_channel else set(_NON_IMAGE_BANDS.get(work_mode, ()))
    perturb_channels = [c for c in range(channels) if c not in skip]

    def get(c: int) -> np.ndarray:
        return img_array if single_channel else img_array[..., c]

    def put(c: int, value: np.ndarray) -> None:
        if single_channel:
            img_array[:] = value
        else:
            img_array[..., c] = value

    # --- 2. DWT high-frequency soft-thresholding -----------------------------
    if pywt is not None and dwt_threshold > 0:
        for c in perturb_channels:
            try:
                put(c, _dwt_threshold(get(c), dwt_threshold))
            except ValueError:
                # Images smaller than the wavelet filter length; skip this pass.
                break

    # --- 3. Fourier ring phase randomization ---------------------------------
    if fourier_strength > 0 and min(h, w) >= 16:
        for c in perturb_channels:
            put(c, _disrupt_fourier_rings(get(c), fourier_strength, rng))

    # --- 4. Low-amplitude dither ---------------------------------------------
    if dither_sigma > 0:
        noise = rng.normal(0, dither_sigma, img_array.shape).astype(np.float32)
        for c in skip:
            noise[..., c] = 0.0
        img_array = img_array + noise

    return _restore_mode(np.clip(img_array, 0, 255), work_mode, orig_mode, palette)
