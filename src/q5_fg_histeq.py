import numpy as np, cv2 as cv, matplotlib.pyplot as plt
from src.utils import imread_color, show_rgb, show_gray, to_uint8

def histeq_from_cdf(vals):
    cdf = np.cumsum(vals)
    cdf_norm = (cdf - cdf.min()) / (cdf.max() - cdf.min() + 1e-9)
    lut = to_uint8(255 * cdf_norm)
    return lut

if __name__ == '__main__':
    img = imread_color('data/q5_foreground.png')
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)

    show_gray('Hue', h); show_gray('Saturation', s); show_gray('Value', v)

    _, mask = cv.threshold(v, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)
    show_gray('Mask', mask)

    fg = cv.bitwise_and(v, v, mask=mask)
    hist = cv.calcHist([fg],[0],mask,[256],[0,256]).ravel()
    lut = histeq_from_cdf(hist)

    v_eq = v.copy()
    v_eq[mask>0] = lut[v[mask>0]]

    hsv_eq = cv.merge([h, s, v_eq])
    out = cv.cvtColor(hsv_eq, cv.COLOR_HSV2BGR)

    show_rgb('Original', img)
    show_rgb('Foreground HistEq Result', out)
    plt.show()
