import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = cv2.imread("a1images/highlights_and_shadows.jpg")

# Convert to LAB
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
L, a, b = cv2.split(lab)

# Normalize L to [0,1] for gamma correction
L_norm = L / 255.0

# Choose gamma (example: 0.5 for brightening)
gamma = 0.5
L_corrected = np.power(L_norm, gamma) * 255
L_corrected = np.uint8(L_corrected)

# Merge corrected L with a, b
lab_corrected = cv2.merge([L_corrected, a, b])
corrected_img = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2BGR)

# Show histograms (L before and after)
plt.figure(figsize=(10,4))
plt.subplot(1,2,1), plt.hist(L.ravel(), 256, [0,256]), plt.title("Original L Histogram")
plt.subplot(1,2,2), plt.hist(L_corrected.ravel(), 256, [0,256]), plt.title("Gamma Corrected L Histogram")
plt.show()

# Show images
plt.figure(figsize=(10,5))
plt.subplot(1,2,1), plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), plt.title("Original")
plt.subplot(1,2,2), plt.imshow(cv2.cvtColor(corrected_img, cv2.COLOR_BGR2RGB)), plt.title("Gamma Corrected")
plt.show()

print("Gamma value used:", gamma)
