import cv2 as cv, numpy as np, matplotlib.pyplot as plt
from utils import imread_color, show_rgb, to_uint8

GAMMA = 0.8

if __name__ == '__main__':
    img = imread_color('a1images/highlights_and_shadows.jpg')
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    L, a, b = cv.split(lab)

    Lf = L.astype(np.float32) / 255.0
    Lg = np.power(Lf, GAMMA)
    L_out = to_uint8(Lg * 255.0)

    lab_out = cv.merge([L_out, a, b])
    out = cv.cvtColor(lab_out, cv.COLOR_LAB2BGR)

    plt.figure(); plt.hist(L.ravel(), bins=256, range=(0,255)); plt.title('L Histogram – Original')
    plt.figure(); plt.hist(L_out.ravel(), bins=256, range=(0,255)); plt.title('L Histogram – Gamma Corrected')

    show_rgb('Original', img)
    show_rgb('Gamma Corrected (LAB L*)', out)
    plt.show()
