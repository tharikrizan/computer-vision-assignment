import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def imread_gray(path):
    img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img

def imread_color(path):
    img = cv.imread(path, cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img

def show_gray(title, img, block=False):
    plt.figure(); plt.imshow(img, cmap='gray'); plt.title(title); plt.axis('off')
    if block: plt.show()

def show_rgb(title, bgr, block=False):
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    plt.figure(); plt.imshow(rgb); plt.title(title); plt.axis('off')
    if block: plt.show()

def hist_gray(img):
    h = cv.calcHist([img],[0],None,[256],[0,256]).ravel()
    return h

def to_uint8(img):
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)
