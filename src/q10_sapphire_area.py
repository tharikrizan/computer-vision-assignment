import numpy as np, cv2 as cv
from src.utils import imread_color, show_rgb, show_gray
import matplotlib.pyplot as plt

F_MM = 8.0
Z_MM = 480.0
PIXEL_PITCH_MM = 0.005

if __name__ == '__main__':
    img = imread_color('data/q10_sapphires.png')

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    lower = (90, 30, 30)
    upper = (140, 255, 255)
    mask = cv.inRange(hsv, lower, upper)

    K = np.ones((5,5), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, K, iterations=2)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, K, iterations=1)
    mask_filled = cv.morphologyEx(mask, cv.MORPH_CLOSE, K, iterations=4)

    num, labels, stats, centroids = cv.connectedComponentsWithStats(mask_filled, connectivity=8)

    pixel_areas = []
    for label in range(1, num):
        pixel_areas.append(int(stats[label, cv.CC_STAT_AREA]))

    scale = (Z_MM / F_MM)**2 * (PIXEL_PITCH_MM**2)
    areas_mm2 = [a * scale for a in pixel_areas]

    print('Pixel areas:', pixel_areas)
    print(f'Scale factor (mm^2 per pixel) assuming p={PIXEL_PITCH_MM*1000:.1f} µm:', scale)
    print('Areas (mm^2):', areas_mm2)

    show_rgb('Original', img)
    show_gray('Mask (filled)', mask_filled)
    plt.show()
