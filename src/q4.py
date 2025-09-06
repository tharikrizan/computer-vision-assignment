import cv2, numpy as np, matplotlib.pyplot as plt

# --- load and split ---
img = cv2.imread('a1images/spider.png')
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(hsv)

# --- choose a and transform S ---
sigma = 70.0
def vibrance_transform_saturation(S, a):
    x = np.arange(256)
    boost = a * 128.0 * np.exp(-((x - 128.0)**2) / (2 * sigma**2))
    lut = np.clip(x + boost, 0, 255).astype(np.uint8)
    S_enh = cv2.LUT(S, lut)
    return S_enh, lut

a = 0.6
S_enh, lut = vibrance_transform_saturation(S, a)

# --- recombine and convert to RGB for plotting ---
hsv_enhanced = cv2.merge([H, S_enh, V])
img_enhanced = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)
img_original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# --- show results ---
plt.figure(figsize=(14,6))
plt.subplot(2,3,1); plt.imshow(img_original); plt.title('Original'); plt.axis('off')
plt.subplot(2,3,2); plt.imshow(img_enhanced); plt.title(f'Vibrance enhanced (a={a})'); plt.axis('off')
plt.subplot(2,3,3); plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)); plt.title('HSV view (RGB interp)'); plt.axis('off')

# show S plane before/after
plt.subplot(2,3,4); plt.imshow(S, cmap='gray'); plt.title('S (original)'); plt.axis('off')
plt.subplot(2,3,5); plt.imshow(S_enh, cmap='gray'); plt.title('S (enhanced)'); plt.axis('off')

# show LUT (transformation curve)
x = np.arange(256)
plt.subplot(2,3,6); plt.plot(x, lut); plt.title('Intensity transformation (S plane)'); plt.xlabel('Input x'); plt.ylabel('f(x)')
plt.tight_layout()
plt.show()
