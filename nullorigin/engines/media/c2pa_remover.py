"""
C2PA / JUMBF / EXIF / XMP / IPTC provenance stripping.

C2PA manifests ride in container-level boxes: APP11 segments in JPEG, tEXt and
iTXt chunks in PNG, and dedicated `c2pa` boxes in WebP/AVIF. Because the
manifest is cryptographically signed over the pixel data, it cannot survive a
re-encode from a bare pixel buffer — so rebuilding the image from raw samples
into a fresh container removes it without needing to parse JUMBF at all.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io

from PIL import Image, ImageOps

# Formats we can safely round-trip. Anything else is passed through untouched
# rather than silently transcoded into something the caller did not ask for.
# Formats that can hold more than one frame or page.
_MULTIFRAME_FORMATS = {"GIF", "WEBP", "TIFF", "PNG"}

_MIME_TO_FORMAT = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/webp": "WEBP",
    "image/tiff": "TIFF",
    "image/bmp": "BMP",
    "image/gif": "GIF",
    "image/avif": "AVIF",
    "image/x-icon": "ICO",
    "image/vnd.microsoft.icon": "ICO",
    "image/jp2": "JPEG2000",
}

# Modes each format can actually encode; anything else must be converted first.
_FORMAT_MODES = {
    "JPEG": {"RGB", "L", "CMYK"},
    "WEBP": {"RGB", "RGBA"},
    "GIF": {"P", "L"},
    "BMP": {"RGB", "L", "P", "1"},
}


def _coerce_mode(img: Image.Image, fmt: str) -> Image.Image:
    """Convert to a mode the target format supports, preserving alpha if possible."""
    allowed = _FORMAT_MODES.get(fmt)
    if allowed is None or img.mode in allowed:
        return img
    if fmt == "JPEG":
        # JPEG has no alpha; flatten onto white rather than dropping the channel.
        if img.mode in ("RGBA", "LA", "PA"):
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
            return background
        return img.convert("RGB")
    if fmt == "WEBP":
        return img.convert("RGBA" if "A" in img.mode else "RGB")
    if fmt == "GIF":
        return img.convert("P", palette=Image.Palette.ADAPTIVE)
    return img.convert("RGB")


def _rebuild_without_metadata(img: Image.Image) -> Image.Image:
    """Copy raw samples into a fresh Image with an empty `info` dict.

    `Image.frombytes` is O(n) in C rather than materializing a Python list of
    every pixel, which matters for the multi-megapixel outputs these providers
    return.
    """
    if img.mode == "P":
        # Preserve the palette explicitly; it lives outside the sample buffer.
        clean = Image.frombytes("P", img.size, img.tobytes())
        palette = img.getpalette()
        if palette:
            clean.putpalette(palette)
        return clean
    return Image.frombytes(img.mode, img.size, img.tobytes())


def purge_c2pa_metadata(
    input_bytes: bytes,
    mime_type: str | None = None,
    output_format: str | None = None,
    disrupt_stego: bool = False,
    stego_options: dict | None = None,
) -> bytes:
    """Strip all provenance metadata from an encoded image.

    `mime_type` selects the output container; when omitted the source format is
    preserved. With `disrupt_stego=True` the frequency-domain perturbation pass
    runs before re-encoding.

    Raises PIL.UnidentifiedImageError if the bytes are not a decodable image.
    """
    if not input_bytes:
        return b""

    with Image.open(io.BytesIO(input_bytes)) as img:
        src_format = img.format or "PNG"
        fmt = (
            output_format
            or _MIME_TO_FORMAT.get((mime_type or "").split(";")[0].strip().lower())
            or src_format
        ).upper()

        frame_count = getattr(img, "n_frames", 1)
        durations, loop = _animation_params(img, frame_count)

        def process(frame: Image.Image) -> Image.Image:
            # Apply orientation, then discard the EXIF that described it.
            oriented = ImageOps.exif_transpose(frame) or frame
            clean = _rebuild_without_metadata(oriented)
            if disrupt_stego:
                from nullorigin.engines.media.stego_breaker import (
                    disrupt_spatial_steganography,
                )

                clean = disrupt_spatial_steganography(clean, **(stego_options or {}))
            clean = _coerce_mode(clean, fmt)
            clean.info = {}
            return clean

        # Multi-frame images must keep every frame. Rebuilding only the first
        # silently discarded animation and every page of a multipage TIFF.
        if frame_count > 1 and fmt in _MULTIFRAME_FORMATS:
            frames = []
            for index in range(frame_count):
                img.seek(index)
                frames.append(process(img.copy()))
            img.seek(0)

            save_kwargs = _save_kwargs(fmt)
            save_kwargs["save_all"] = True
            save_kwargs["append_images"] = frames[1:]
            if fmt in ("GIF", "WEBP"):
                if durations:
                    save_kwargs["duration"] = durations
                save_kwargs["loop"] = loop
            if fmt == "GIF":
                save_kwargs.pop("optimize", None)

            output_buffer = io.BytesIO()
            frames[0].save(output_buffer, **save_kwargs)
            return output_buffer.getvalue()

        clean = process(img)
        output_buffer = io.BytesIO()
        clean.save(output_buffer, **_save_kwargs(fmt))
        return output_buffer.getvalue()


def _animation_params(img: Image.Image, frame_count: int) -> tuple[list[int], int]:
    """Collect per-frame durations and the loop count from a multi-frame image."""
    if frame_count <= 1:
        return [], 0
    durations: list[int] = []
    for index in range(frame_count):
        try:
            img.seek(index)
        except EOFError:
            break
        durations.append(int(img.info.get("duration", 100)))
    loop = int(img.info.get("loop", 0))
    img.seek(0)
    return durations, loop


def _save_kwargs(fmt: str) -> dict:
    kwargs: dict = {"format": fmt}
    if fmt == "JPEG":
        kwargs.update(quality=95, optimize=True, subsampling=0, exif=b"")
    elif fmt == "PNG":
        kwargs.update(optimize=True)
    elif fmt == "WEBP":
        kwargs.update(quality=95, method=4)
    elif fmt == "TIFF":
        kwargs.update(compression="tiff_lzw")
    return kwargs


def purge_image_metadata(image_bytes: bytes, output_format: str | None = None) -> bytes:
    """Backwards-compatible alias (directive Section 6.4)."""
    return purge_c2pa_metadata(image_bytes, output_format=output_format)


def inspect_metadata(image_bytes: bytes) -> dict:
    """Report the provenance-bearing fields present, for benchmark verification."""
    if not image_bytes:
        return {}
    with Image.open(io.BytesIO(image_bytes)) as img:
        info = {k: v for k, v in (img.info or {}).items() if k not in ("transparency",)}
        exif = None
        try:
            raw_exif = img.getexif()
            exif = {str(k): str(v)[:120] for k, v in raw_exif.items()} if raw_exif else None
        except Exception:
            exif = None
        text_chunks = dict(getattr(img, "text", {}) or {})
        return {
            "format": img.format,
            "mode": img.mode,
            "size": img.size,
            "info_keys": sorted(info),
            "text_chunks": text_chunks,
            "exif": exif,
            # APP11 is the JPEG marker C2PA manifests are stored in.
            "has_app11_jumbf": b"JP" in image_bytes[:4096] and b"c2pa" in image_bytes[:65536].lower(),
            "has_c2pa_marker": b"c2pa" in image_bytes.lower() or b"jumbf" in image_bytes.lower(),
        }
