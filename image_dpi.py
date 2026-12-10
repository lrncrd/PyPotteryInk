"""Resolution (DPI) of a drawing, to write it back in the images made from it."""
import math


def dpi_of(img):
    """Arguments for `Image.save` that keep the resolution of `img`, the image as opened from disk:
    {"dpi": (x, y)}, or {} when the file states none (or a meaningless one).

    Read it right after opening: an image built from scratch or returned by a model has lost it."""
    try:
        x, y = (float(v) for v in img.info.get("dpi"))
    except (TypeError, ValueError, ZeroDivisionError):
        return {}
    if not all(math.isfinite(v) and v > 0 for v in (x, y)):
        return {}
    return {"dpi": (x, y)}
