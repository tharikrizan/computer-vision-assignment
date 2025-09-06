import numpy as np, cv2 as cv, matplotlib.pyplot as plt
from utils import imread_gray, show_gray, hist_gray, to_uint8

def build_lut(points):
    xs, ys = points[:,0], points[:,1]
    lut = np.interp(np.arange(256), xs, ys)
    return to_uint8(lut)

white_points = np.array([[0,0],[80,60],[140,180],[255,255]], dtype=np.float32)
gray_points  = np.array([[0,0],[60,110],[120,200],[255,255]], dtype=np.float32)

if __name__ == '__main__':
    img = imread_gray('a1images/brain_proton_density_slice.png')
    h = hist_gray(img); plt.figure(); plt.plot(h); plt.title('Brain PD Histogram')

    lut_white = build_lut(white_points)
    lut_gray  = build_lut(gray_points)

    out_white = cv.LUT(img, lut_white)
    out_gray  = cv.LUT(img, lut_gray)

    plt.figure(); plt.plot(lut_white); plt.title('LUT – White Matter')
    plt.figure(); plt.plot(lut_gray); plt.title('LUT – Gray Matter')

    show_gray('Original', img)
    show_gray('White Matter Enhanced', out_white)
    show_gray('Gray Matter Enhanced', out_gray)
    plt.show()
