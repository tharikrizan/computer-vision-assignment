import numpy as np, cv2 as cv
from src.utils import imread_gray, show_gray
import matplotlib.pyplot as plt

def zoom_nearest(img, s):
    h, w = img.shape[:2]
    new_h, new_w = int(h*s), int(w*s)
    y = (np.arange(new_h) / s).astype(np.float32)
    x = (np.arange(new_w) / s).astype(np.float32)
    yi = np.clip(np.round(y).astype(int), 0, h-1)
    xi = np.clip(np.round(x).astype(int), 0, w-1)
    out = img[yi][:, xi]
    return out

def zoom_bilinear(img, s):
    h, w = img.shape[:2]
    new_h, new_w = int(h*s), int(w*s)
    y = (np.arange(new_h) / s)
    x = (np.arange(new_w) / s)
    x0 = np.floor(x).astype(int); x1 = np.clip(x0+1, 0, w-1)
    y0 = np.floor(y).astype(int); y1 = np.clip(y0+1, 0, h-1)
    wx = (x - x0)[None,:]
    wy = (y - y0)[:,None]

    Ia = img[y0][:, x0]
    Ib = img[y0][:, x1]
    Ic = img[y1][:, x0]
    Id = img[y1][:, x1]

    top = (1-wx)*Ia + wx*Ib
    bottom = (1-wx)*Ic + wx*Id
    out = (1-wy)*top + wy*bottom
    return out.astype(img.dtype)

def normalized_ssd(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    ssd = np.mean((a-b)**2)
    norm = np.mean(a**2) + 1e-9
    return ssd / norm

if __name__ == '__main__':
    small = imread_gray('data/q7_small1.png')
    large = imread_gray('data/q7_large1.png')

    s = 4.0
    up_nn = zoom_nearest(small, s)
    up_bl = zoom_bilinear(small, s)

    H = min(up_nn.shape[0], large.shape[0])
    W = min(up_nn.shape[1], large.shape[1])
    up_nn_c = up_nn[:H,:W]; up_bl_c = up_bl[:H,:W]; large_c = large[:H,:W]

    ssd_nn = normalized_ssd(up_nn_c, large_c)
    ssd_bl = normalized_ssd(up_bl_c, large_c)
    print('Normalized SSD (Nearest):', ssd_nn)
    print('Normalized SSD (Bilinear):', ssd_bl)

    show_gray('Upscaled (NN)', up_nn)
    show_gray('Upscaled (Bilinear)', up_bl)
    plt.show()
