import numpy as np, cv2 as cv, matplotlib.pyplot as plt
from src.utils import imread_color, show_rgb, to_uint8

SIGMA = 70.0
A_CHOSEN = 0.6

def vibrance_transform(x, a=A_CHOSEN, sigma=SIGMA):
    x = x.astype(np.float32)
    bump = a * 128.0 * np.exp(-((x - 128.0)**2) / (2.0 * sigma**2))
    y = np.minimum(x + bump, 255.0)
    return to_uint8(y)

if __name__ == '__main__':
    img = imread_color('data/q4_vibrance.png')
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)

    s_enh = vibrance_transform(s)
    hsv_out = cv.merge([h, s_enh, v])
    out = cv.cvtColor(hsv_out, cv.COLOR_HSV2BGR)

    xs = np.arange(256, dtype=np.float32)
    ys = vibrance_transform(xs)
    plt.figure(); plt.plot(xs, ys); plt.title(f'Vibrance Transform (a={A_CHOSEN}, sigma={SIGMA})')

    show_rgb('Original', img)
    show_rgb('Vibrance Enhanced', out)
    plt.show()
