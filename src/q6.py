import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- helper for display normalization ---
def show_gray(name, img, cmap='gray'):
    plt.imshow(img, cmap=cmap)
    plt.title(name)
    plt.axis('off')

def normalize_to_uint8(img):
    """Scale array to 0..255 and convert to uint8 for display."""
    mn, mx = img.min(), img.max()
    if mx == mn:
        return np.uint8(np.clip(img, 0, 255))
    scaled = 255.0 * (img - mn) / (mx - mn)
    return np.uint8(scaled)

# --- load image as grayscale ---
img = cv2.imread('a1images/jeniffer.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("Replace 'jeniffer.jpg' with your image path")
img_f = img.astype(np.float32)

# --- Sobel kernels ---
Kx = np.array([[1, 0, -1],
               [2, 0, -2],
               [1, 0, -1]], dtype=np.float32)
Ky = np.array([[1,  2,  1],
               [0,  0,  0],
               [-1, -2, -1]], dtype=np.float32)

# -------------------------
# (a) Use cv2.filter2D (Sobel via filter2D)
# -------------------------
Gx_a = cv2.filter2D(img_f, ddepth=cv2.CV_32F, kernel=Kx)
Gy_a = cv2.filter2D(img_f, ddepth=cv2.CV_32F, kernel=Ky)
mag_a = np.sqrt(Gx_a**2 + Gy_a**2)
dir_a = np.arctan2(Gy_a, Gx_a)  # radians

# -------------------------
# (b) Manual Sobel implementation (explicit convolution)
# -------------------------
def convolve2d(image, kernel):
    """Simple 2D convolution (no padding beyond replicate)."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh//2, kw//2
    # pad using replicate (edge)
    img_p = np.pad(image, ((pad_h, pad_h),(pad_w, pad_w)), mode='edge')
    out = np.zeros_like(image, dtype=np.float32)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = img_p[i:i+kh, j:j+kw]
            out[i,j] = np.sum(region * kernel)
    return out

Gx_b = convolve2d(img_f, Kx)
Gy_b = convolve2d(img_f, Ky)
mag_b = np.sqrt(Gx_b**2 + Gy_b**2)
dir_b = np.arctan2(Gy_b, Gx_b)

# -------------------------
# (c) Separable filtering (use the decomposition)
#     Kx = [1 2 1]^T * [1 0 -1]
#     Ky = [1 0 -1]^T * [1 2 1]
# -------------------------
# Define 1D kernels
k_col = np.array([1, 2, 1], dtype=np.float32).reshape(3,1)  # column
k_row = np.array([1, 0, -1], dtype=np.float32).reshape(1,3) # row
# For Gx: first convolve with column, then with row
tmp = cv2.filter2D(img_f, ddepth=cv2.CV_32F, kernel=k_col)   # vertical smoothing
Gx_c = cv2.filter2D(tmp, ddepth=cv2.CV_32F, kernel=k_row)     # horizontal derivative

# For Gy: can be built as transpose: [1 0 -1]^T * [1 2 1]
k_col2 = np.array([1, 0, -1], dtype=np.float32).reshape(3,1)
k_row2 = np.array([1, 2, 1], dtype=np.float32).reshape(1,3)
tmp2 = cv2.filter2D(img_f, ddepth=cv2.CV_32F, kernel=k_col2)
Gy_c = cv2.filter2D(tmp2, ddepth=cv2.CV_32F, kernel=k_row2)

mag_c = np.sqrt(Gx_c**2 + Gy_c**2)
dir_c = np.arctan2(Gy_c, Gx_c)

# -------------------------
# Compare results numerically (small tolerances)
# -------------------------
def compare(a, b, name):
    diff = np.abs(a - b)
    print(f"{name}: max diff={diff.max():.4f}, mean diff={diff.mean():.4f}")

compare(Gx_a, Gx_b, "Gx (filter2D vs manual)")
compare(Gx_a, Gx_c, "Gx (filter2D vs separable)")
compare(Gy_a, Gy_b, "Gy (filter2D vs manual)")
compare(Gy_a, Gy_c, "Gy (filter2D vs separable)")
compare(mag_a, mag_b, "Mag (filter2D vs manual)")
compare(mag_a, mag_c, "Mag (filter2D vs separable)")

# -------------------------
# Display images (Gx, Gy, magnitude) normalized to 0..255
# -------------------------
plt.figure(figsize=(12,8))

plt.subplot(3,3,1); show_gray("Original", img)
plt.subplot(3,3,2); show_gray("Gx (filter2D)", normalize_to_uint8(Gx_a))
plt.subplot(3,3,3); show_gray("Gy (filter2D)", normalize_to_uint8(Gy_a))

plt.subplot(3,3,4); show_gray("Gx (manual)", normalize_to_uint8(Gx_b))
plt.subplot(3,3,5); show_gray("Gy (manual)", normalize_to_uint8(Gy_b))
plt.subplot(3,3,6); show_gray("Magnitude (manual)", normalize_to_uint8(mag_b))

plt.subplot(3,3,7); show_gray("Gx (separable)", normalize_to_uint8(Gx_c))
plt.subplot(3,3,8); show_gray("Gy (separable)", normalize_to_uint8(Gy_c))
plt.subplot(3,3,9); show_gray("Magnitude (separable)", normalize_to_uint8(mag_c))

plt.tight_layout()
plt.show()
