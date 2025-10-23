import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Baca gambar
img_path = r"C:\Users\gsyei\OneDrive\Documents\COLLEGE\Semester 5\[9] Pengolahan Citra Digital [Bu Zunita]\colorChange_mono\CAT CUTE.jpg"
img = cv2.imread(img_path)

if img is None:
    print("Gambar tidak ditemukan! Cek path-nya.")
    exit()

# Ubah dari BGR ke RGB agar warnanya tampil benar di matplotlib
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Variabel global untuk menyimpan koordinat dan nilai RGB terakhir
last_pixel = {"x": 0, "y": 0, "r": 0, "g": 0, "b": 0}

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

# --- 2. Pisahkan kanal warna ---
r, g, b = cv2.split(img_rgb)

# --- 3. Konversi ke Grayscale (8-bit) ---
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- 4. Konversi ke Biner (Hitam Putih) ---
_, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

# --- 5. Tampilkan semua hasil dalam 1 figure ---
plt.figure(figsize=(14, 8))
plt.suptitle("Analisis Citra RGB - Grayscale - Biner", fontsize=16, fontweight='bold')

plt.subplot(2, 3, 1)
plt.imshow(img_rgb)
plt.title("Citra RGB (Truecolor 24-bit)")
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(r, cmap='Reds')
plt.title("Kanal Merah (R)")
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(g, cmap='Greens')
plt.title("Kanal Hijau (G)")
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(b, cmap='Blues')
plt.title("Kanal Biru (B)")
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(gray, cmap='gray')
plt.title("Citra Grayscale (8-bit)")
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(binary, cmap='gray')
plt.title("Citra Biner (Hitam Putih)")
plt.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
