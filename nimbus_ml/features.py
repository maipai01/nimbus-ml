"""Hand-crafted colour + texture features for the sky ROI (OpenCV / NumPy only).

Used by the cloud classifier (SVM) in cloud.py:
  - HSV histograms (hue of coloured pixels, saturation, value)
  - grey-level statistics (mean, std, percentiles)
  - pixel-class fractions (blue sky / cloud / dark cloud)
  - texture: uniform-LBP histogram, mean gradient magnitude, Laplacian variance
  - colour ratios: blue/red ratio and dark-channel mean (rain clouds are grey and flat)
"""
import cv2
import numpy as np

SIZE = (256, 192)


def _lbp_hist(gray: np.ndarray) -> np.ndarray:
    """8-neighbour LBP collapsed to 10 bins: uniform patterns by number of ones (0..8) + non-uniform."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = [(g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.uint8) for dy, dx in offs]
    ones = sum(bits)
    transitions = sum((bits[i] != bits[(i + 1) % 8]).astype(np.uint8) for i in range(8))
    code = np.where(transitions <= 2, ones, 9)
    hist = np.bincount(code.ravel(), minlength=10).astype(np.float32)
    return hist / hist.sum()


def extract(img_bgr: np.ndarray, sky_frac: float = 1.0) -> np.ndarray:
    h = img_bgr.shape[0]
    roi = img_bgr[: max(1, int(h * sky_frac)), :]
    roi = cv2.resize(roi, SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    n = float(H.size)
    coloured = S > 30
    f = []
    f += list(np.histogram(H[coloured], bins=12, range=(0, 180))[0] / n)
    f += list(np.histogram(S, bins=8, range=(0, 256))[0] / n)
    f += list(np.histogram(V, bins=8, range=(0, 256))[0] / n)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gf = gray.astype(np.float32) / 255
    f += [gf.mean(), gf.std(), *np.percentile(gf, [10, 50, 90])]

    blue = (H >= 90) & (H <= 130) & (S > 50) & (V > 70)
    cloud = (S < 60) & (V >= 110) & ~blue
    dark = (S < 70) & (V >= 35) & (V < 110) & ~blue
    f += [blue.mean(), cloud.mean(), dark.mean()]

    f += list(_lbp_hist(gray))
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    f += [float(np.sqrt(gx * gx + gy * gy).mean()), float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()))]

    b, g, r = [x.astype(np.float32) for x in cv2.split(roi)]
    f += [float((b / (r + 1)).mean() / 4), float(np.minimum(np.minimum(b, g), r).mean() / 255)]
    return np.asarray(f, dtype=np.float32)
