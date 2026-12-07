"""Generated barcode images for tests, on any zxing-cpp version.

zxing-cpp 3.x deprecates write_barcode(format, text, width, height, quiet_zone) in
favour of create_barcode + write_barcode_to_image, which has no width/height. Like the
old call, the symbol is enlarged by a whole number of pixels per module to fit
width x height (2D symbols keep their aspect ratio, 1D bars are stretched to the
height), and a white quiet zone is added, so the output is about, not exactly, that size.
2.x uses write_barcode directly.
"""
import numpy as np
import zxingcpp

TWO_D = ("QR", "DATAMATRIX", "AZTEC", "PDF417", "MAXICODE")


def render(fmt, text, width, height, quiet_zone=20):
    """Grayscale uint8 image of the symbol with a white quiet_zone border."""
    if not hasattr(zxingcpp, "create_barcode"):
        return np.array(zxingcpp.write_barcode(fmt, text, width, height, quiet_zone=quiet_zone))
    image = np.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, fmt), add_quiet_zones=False))
    rows, cols = image.shape[:2]
    sx = max(1, (width - 2 * quiet_zone) // cols)
    two_d = any(name in fmt.name.upper().replace(" ", "") for name in TWO_D)
    if two_d:
        scale = min(sx, max(1, (height - 2 * quiet_zone) // rows))
        image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
    else:   # 1D: every row is the same, so stretch the bars to the height
        image = np.repeat(np.repeat(image[:1], max(rows, height - 2 * quiet_zone), axis=0), sx, axis=1)
    return np.pad(image, quiet_zone, constant_values=255).astype(np.uint8)
