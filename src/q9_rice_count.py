import numpy as np, cv2 as cv
from src.utils import imread_gray, show_gray
import matplotlib.pyplot as plt

K = np.ones((3,3), np.uint8)

def preprocess(img, mode='gaussian'):
    if mode=='gaussian':
        return cv.GaussianBlur(img, (5,5), 1.0)
    elif mode=='median':
        return cv.medianBlur(img, 3)
    else:
        return img

if __name__ == '__main__':
    a = imread_gray('data/q9_rice_a.png')
    b = imread_gray('data/q9_rice_b.png')

    a_d = preprocess(a, 'gaussian')
    b_d = preprocess(b, 'median')

    _, a_bin = cv.threshold(a_d, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)
    _, b_bin = cv.threshold(b_d, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)

    a_m = cv.morphologyEx(a_bin, cv.MORPH_OPEN, K, iterations=2)
    a_m = cv.morphologyEx(a_m, cv.MORPH_CLOSE, K, iterations=2)

    b_m = cv.morphologyEx(b_bin, cv.MORPH_OPEN, K, iterations=2)
    b_m = cv.morphologyEx(b_m, cv.MORPH_CLOSE, K, iterations=2)

    na, labels_a, stats_a, _ = cv.connectedComponentsWithStats(a_m, connectivity=8)
    nb, labels_b, stats_b, _ = cv.connectedComponentsWithStats(b_m, connectivity=8)

    count_a = na - 1
    count_b = nb - 1

    print('Rice grains (a):', count_a)
    print('Rice grains (b):', count_b)

    show_gray('A - Binary Clean', a_m)
    show_gray('B - Binary Clean', b_m)
    plt.show()
