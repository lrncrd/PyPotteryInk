"""Resolution (DPI) of a drawing, to write it back in the images made from it."""
import math
import struct

_PS_RESOLUTION = 0x03ED   # Photoshop "ResolutionInfo" resource
_PS_TIFF_TAG = 34377      # Photoshop resources inside a TIFF


def _usable(x, y):
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return (x, y) if all(math.isfinite(v) and v > 0 for v in (x, y)) else None


def _photoshop_resources(img):
    """Photoshop resources of the file as {id: bytes}: JPEG (APP13, parsed by Pillow) or TIFF (tag 34377)."""
    res = img.info.get("photoshop")
    if isinstance(res, dict):
        return res
    tags = getattr(img, "tag_v2", None)
    raw = tags.get(_PS_TIFF_TAG) if tags is not None else None
    if isinstance(raw, (tuple, list)):
        raw = bytes(raw)
    if not isinstance(raw, (bytes, bytearray)):
        return {}
    out, i = {}, 0
    try:
        while i + 12 <= len(raw) and raw[i:i + 4] == b"8BIM":
            rid = struct.unpack(">H", raw[i + 4:i + 6])[0]
            name_len = raw[i + 6]
            i += 6 + 1 + name_len + ((1 + name_len) % 2)     # Pascal name, padded to an even length
            size = struct.unpack(">I", raw[i:i + 4])[0]
            out[rid] = bytes(raw[i + 4:i + 4 + size])
            i += 4 + size + size % 2
    except (struct.error, IndexError):
        pass
    return out


def _photoshop_dpi(img):
    """Resolution saved by Photoshop, which is the one Photoshop shows. Stored in pixels per inch
    (16.16 fixed point) whatever the unit chosen for display."""
    data = _photoshop_resources(img).get(_PS_RESOLUTION)
    if isinstance(data, dict):      # JPEG: Pillow has already decoded it
        return _usable(data.get("XResolution"), data.get("YResolution"))
    if not data or len(data) < 16:
        return None
    h_res, v_res = struct.unpack(">I", data[0:4])[0], struct.unpack(">I", data[8:12])[0]
    return _usable(h_res / 65536, v_res / 65536)


def dpi_of(img):
    """Arguments for `Image.save` that keep the resolution of `img`, the image as opened from disk:
    {"dpi": (x, y)}, or {} when the file states none (or a meaningless one).

    The resolution saved by Photoshop comes first: Photoshop shows that one, and a JPEG can have it
    alone (Pillow then finds no resolution, or a default 72). Then the standard one (JFIF, EXIF, TIFF, PNG).

    Read it right after opening: an image built from scratch or returned by a model has lost it."""
    try:
        dpi = _photoshop_dpi(img)
    except Exception:
        dpi = None
    if dpi is None:
        try:
            dpi = _usable(*img.info.get("dpi"))
        except TypeError:
            dpi = None
    return {"dpi": dpi} if dpi else {}
