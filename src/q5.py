import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---- load image ----
img_bgr = cv2.imread("a1images/spider.png")   # REPLACE filename if needed
if img_bgr is None:
    raise FileNotFoundError("Couldn't find 'spider.png' in working folder")

# ---- (a) Split into H, S, V and display them ----
img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(img_hsv)

# display H, S, V as grayscale images
plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(H, cmap='gray'); plt.title('Hue (H)'); plt.axis('off')
plt.subplot(1,3,2); plt.imshow(S, cmap='gray'); plt.title('Saturation (S)'); plt.axis('off')
plt.subplot(1,3,3); plt.imshow(V, cmap='gray'); plt.title('Value (V)'); plt.axis('off')
plt.suptitle("H, S, V planes (grayscale)")
plt.show()

# ---- (b) Select plane and threshold to extract foreground mask ----
# We choose the Value plane (V) here and use Otsu thresholding.
# If S separates foreground better, swap V->S below.
blur = cv2.GaussianBlur(V, (5,5), 0)
ret, mask_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# mask_otsu is 255 for foreground candidates, 0 for background.

# Morphological cleanup: remove small noise and fill small holes
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
mask_clean = cv2.morphologyEx(mask_otsu, cv2.MORPH_OPEN, kernel, iterations=1)
mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=2)

plt.figure(figsize=(8,4))
plt.subplot(1,2,1); plt.imshow(mask_otsu, cmap='gray'); plt.title("Otsu mask (raw)"); plt.axis('off')
plt.subplot(1,2,2); plt.imshow(mask_clean, cmap='gray'); plt.title("Mask after morphology"); plt.axis('off')
plt.show()

# Convert mask to boolean index
mask_bool = mask_clean > 0

# ---- (c) Extract foreground using bitwise_and and compute histogram ----
# Extract foreground pixels in Value plane (for equalization)
V_foreground = np.zeros_like(V)
V_foreground[mask_bool] = V[mask_bool]

# Compute histogram of foreground intensities (0..255)
hist_fore, bins = np.histogram(V_foreground[mask_bool], bins=256, range=(0,256))
# hist_fore[k] = number of foreground pixels with intensity k

plt.figure(figsize=(8,3))
plt.plot(hist_fore); plt.title("Histogram of foreground (Value plane)"); plt.xlabel("Intensity"); plt.ylabel("Count")
plt.show()

# ---- (d) CDF (cumulative sum) ----
cdf = hist_fore.cumsum()            # cumulative counts for intensities 0..255
# number of foreground pixels:
num_fg = cdf[-1]
if num_fg == 0:
    raise ValueError("Foreground mask is empty! Try a different plane or threshold.")

# Normalize CDF to range [0,1]
cdf_norm = cdf / num_fg

plt.figure(figsize=(8,3))
plt.plot(cdf_norm); plt.title("Normalized CDF of foreground"); plt.xlabel("Intensity"); plt.ylabel("CDF")
plt.show()

# ---- (e) Histogram-equalize the foreground using the formulas ----
# Standard discrete equalization mapping for each intensity k:
# s_k = round( (cdf(k) - cdf_min) / (1 - cdf_min) * (L-1) ), where L=256 and cdf_min = first non-zero cdf value
cdf_nonzero = cdf[cdf > 0]
cdf_min = cdf_nonzero[0] / num_fg   # normalized
L = 256

# Compute mapping LUT for intensities 0..255 using only foreground CDF
lut = np.zeros(256, dtype=np.uint8)
for k in range(256):
    if cdf[k] == 0:
        lut[k] = 0
    else:
        # normalized cdf at k:
        cdf_k_norm = cdf[k] / num_fg
        s_k = round((cdf_k_norm - cdf_min) / (1.0 - cdf_min) * (L - 1))
        # clip and assign
        lut[k] = np.clip(s_k, 0, 255)

# Apply lut to entire V plane but only use values at foreground indices
V_equalized = V.copy()
# Map only foreground intensities
V_equalized[mask_bool] = lut[V[mask_bool]]

# ---- (f) Extract background and recombine with equalized foreground ----
# If you want the final color image to show changes only in V plane:
hsv_result = cv2.merge([H, S, V_equalized])
img_result_bgr = cv2.cvtColor(hsv_result, cv2.COLOR_HSV2BGR)

# For comparison: original BGR image, foreground-only (colored), and final result
foreground_colored = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_clean) # original colors in foreground
background_only = img_bgr.copy()
background_only[mask_bool] = 0

# Show original, mask, foreground extracted, and result
plt.figure(figsize=(12,8))
plt.subplot(2,2,1); plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)); plt.title("Original"); plt.axis('off')
plt.subplot(2,2,2); plt.imshow(mask_clean, cmap='gray'); plt.title("Foreground Mask"); plt.axis('off')
plt.subplot(2,2,3); plt.imshow(cv2.cvtColor(foreground_colored, cv2.COLOR_BGR2RGB)); plt.title("Foreground (original colors)"); plt.axis('off')
plt.subplot(2,2,4); plt.imshow(cv2.cvtColor(img_result_bgr, cv2.COLOR_BGR2RGB)); plt.title("Final (foreground equalized)"); plt.axis('off')
plt.tight_layout()
plt.show()
