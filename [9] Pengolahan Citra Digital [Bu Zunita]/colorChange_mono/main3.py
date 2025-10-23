import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# === Bagian 1: Baca gambar ===
path = r"C:\Users\gsyei\OneDrive\Documents\COLLEGE\Semester 5\[9] Pengolahan Citra Digital [Bu Zunita]\colorChange_mono\CAT CUTE.jpg"
img = cv2.imread(path)

if img is None:
    print("❌ Gambar tidak ditemukan! Periksa kembali path-nya.")
    exit()

# === Bagian 2: Menampilkan gambar asli + koordinat pixel di dekat kursor ===
def show_pixel_value(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        # Salin ulang gambar agar teks tidak menumpuk
        display_img = img.copy()

        # Ambil nilai pixel
        b, g, r = img[y, x]

        # Teks koordinat & nilai RGB
        text = f"({x}, {y}) | R:{r} G:{g} B:{b}"

        # Tampilkan teks di dekat kursor
        cv2.putText(display_img, text, (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(display_img, text, (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Tampilkan gambar dengan overlay teks
        cv2.imshow("Original Image (Interactive)", display_img)

# Jalankan tampilan interaktif
cv2.imshow("Original Image (Interactive)", img)
cv2.setMouseCallback("Original Image (Interactive)", show_pixel_value)

# === Bagian 3: Pisah channel RGB ===
b, g, r = cv2.split(img)
rgb_image = cv2.merge([r, g, b])
red_channel = cv2.merge([r, np.zeros_like(r), np.zeros_like(r)])
green_channel = cv2.merge([np.zeros_like(g), g, np.zeros_like(g)])
blue_channel = cv2.merge([np.zeros_like(b), np.zeros_like(b), b])

# === Bagian 4: Grayscale dan Binary ===
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

# === Bagian 5: Plot hasil dalam satu window ===
plt.figure(figsize=(22, 12))

# 1. Gambar asli
plt.subplot(3, 4, 1)
plt.imshow(rgb_image)
plt.title("Gambar Asli")
plt.axis("off")

# 2. Histogram RGB
plt.subplot(3, 4, 2)
plt.hist(r.ravel(), bins=256, color='r', alpha=0.5, label='Red')
plt.hist(g.ravel(), bins=256, color='g', alpha=0.5, label='Green')
plt.hist(b.ravel(), bins=256, color='b', alpha=0.5, label='Blue')
plt.title("Histogram RGB")
plt.legend()

# 3. Red Channel
plt.subplot(3, 4, 3)
plt.imshow(red_channel)
plt.title("Red Channel")
plt.axis("off")

plt.subplot(3, 4, 4)
plt.hist(r.ravel(), bins=256, color='r')
plt.title("Histogram Red")

# 4. Green Channel
plt.subplot(3, 4, 5)
plt.imshow(green_channel)
plt.title("Green Channel")
plt.axis("off")

plt.subplot(3, 4, 6)
plt.hist(g.ravel(), bins=256, color='g')
plt.title("Histogram Green")

# 5. Blue Channel
plt.subplot(3, 4, 7)
plt.imshow(blue_channel)
plt.title("Blue Channel")
plt.axis("off")

plt.subplot(3, 4, 8)
plt.hist(b.ravel(), bins=256, color='b')
plt.title("Histogram Blue")

# 6. Grayscale
plt.subplot(3, 4, 9)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale")
plt.axis("off")

plt.subplot(3, 4, 10)
plt.hist(gray.ravel(), bins=256, color='gray')
plt.title("Histogram Grayscale")

# 7. Binary
plt.subplot(3, 4, 11)
plt.imshow(binary, cmap='gray')
plt.title("Binary (Hitam Putih)")
plt.axis("off")

plt.subplot(3, 4, 12)
plt.hist(binary.ravel(), bins=2, color='black')
plt.title("Histogram Binary")

# === Atur layout ===
plt.tight_layout(pad=4.0, w_pad=2.5, h_pad=3.0)
plt.subplots_adjust(wspace=0.6, hspace=0.9)

plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()
