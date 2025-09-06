import numpy as np, cv2 as cv
from src.utils import imread_color, show_rgb
import matplotlib.pyplot as plt

if __name__ == '__main__':
    img = imread_color('data/q8_flower.png')
    h, w = img.shape[:2]

    mask = np.zeros((h,w), np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)

    rect = (int(0.1*w), int(0.1*h), int(0.8*w), int(0.8*h))
    cv.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv.GC_INIT_WITH_RECT)

    mask2 = np.where((mask==cv.GC_FGD) | (mask==cv.GC_PR_FGD), 1, 0).astype(np.uint8)

    fg = cv.bitwise_and(img, img, mask=mask2*255)
    bg = cv.bitwise_and(img, img, mask=(1-mask2)*255)

    bg_blur = cv.GaussianBlur(bg, (0,0), sigmaX=8, sigmaY=8)
    out = fg + bg_blur

    show_rgb('Mask', cv.cvtColor(mask2*255, cv.COLOR_GRAY2BGR))
    show_rgb('Foreground', fg)
    show_rgb('Background', bg)
    show_rgb('Original', img)
    show_rgb('Enhanced (Blurred Background)', out)
    plt.show()
