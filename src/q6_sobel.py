import numpy as np, cv2 as cv
from utils import imread_gray, show_gray, to_uint8
import matplotlib.pyplot as plt

KX = np.array([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=np.float32)
KY = np.array([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=np.float32)

def conv2(img, k):
    h, w = img.shape
    kh, kw = k.shape
    pad_y, pad_x = kh//2, kw//2
    padded = cv.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv.BORDER_REPLICATE)
    out = np.zeros_like(img, dtype=np.float32)
    for y in range(h):
        for x in range(w):
            roi = padded[y:y+kh, x:x+kw].astype(np.float32)
            out[y,x] = np.sum(roi * k)
    return out

V = np.array([1,2,1], dtype=np.float32).reshape(-1,1)
H = np.array([1,0,-1], dtype=np.float32).reshape(1,-1)

if __name__ == '__main__':
    img = imread_gray('a1images/jeniffer.jpg')

    gx_a = cv.filter2D(img, cv.CV_32F, KX)
    gy_a = cv.filter2D(img, cv.CV_32F, KY)

    gx_b = conv2(img, KX)
    gy_b = conv2(img, KY)

    tmp = cv.filter2D(img, cv.CV_32F, V)
    gx_c = cv.filter2D(tmp, cv.CV_32F, H)
    tmp2 = cv.filter2D(img, cv.CV_32F, H.T)
    gy_c = cv.filter2D(tmp2, cv.CV_32F, V.T)

    mag_a = to_uint8(np.hypot(gx_a, gy_a))
    mag_b = to_uint8(np.hypot(gx_b, gy_b))
    mag_c = to_uint8(np.hypot(gx_c, gy_c))

    show_gray('Sobel Magnitude – (a) filter2D', mag_a)
    show_gray('Sobel Magnitude – (b) manual', mag_b)
    show_gray('Sobel Magnitude – (c) separable', mag_c)
    plt.show()
