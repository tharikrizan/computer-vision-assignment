import numpy as np, cv2 as cv

import matplotlib.pyplot as plt

from utils import imread_gray, show_gray, to_uint8

# Edit the 'points' array to match Fig.1(a)
points = np.array([
    [0, 0], [50, 100], [100, 175], [150, 150], [200, 200], [255, 255]
], dtype=np.float32)

def build_lut(points):
    xs, ys = points[:,0], points[:,1]
    lut = np.interp(np.arange(256), xs, ys)
    return to_uint8(lut)

if __name__ == '__main__':
    img = imread_gray('a1images/emma.jpg')
    lut = build_lut(points)
    out = cv.LUT(img, lut)
    show_gray('Input', img)
    show_gray('Transformed', out)
    plt.show()
