import cv2
import matplotlib.pyplot as plt

# membaca gambar dari file
img = cv2.imread(r"C:\Users\gsyei\OneDrive\Documents\COLLEGE\Semester 5\[9] Pengolahan Citra Digital [Bu Zunita]\colorChange_mono\CAT CUTE.jpg")

# memastikan gambar terbaca
if img is None:
    print("❌ Gambar tidak ditemukan! Cek path file kamu.")
    exit()

# ubah BGR ke RGB untuk menampilkan dengan matplotlib
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ubah ke grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ubah ke gambar biner (hitam putih)
_, bw = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

# hitung histogram grayscale
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

# tampilkan semua hasil dalam satu figure
plt.figure(figsize=(18, 5))

# Gambar asli
plt.subplot(1, 4, 1)
plt.imshow(img_rgb)
plt.title("Gambar Asli (RGB)")
plt.axis("off")

# Gambar grayscale
plt.subplot(1, 4, 2)
plt.imshow(gray, cmap='gray')
plt.title("Gambar Grayscale")
plt.axis("off")

# Gambar hitam putih
plt.subplot(1, 4, 3)
plt.imshow(bw, cmap='gray')
plt.title("Gambar Hitam Putih (Biner)")
plt.axis("off")

# Histogram grayscale
plt.subplot(1, 4, 4)
plt.plot(hist, color='black')
plt.title("Histogram Derajat Keabuan")
plt.xlabel("Nilai Intensitas (0 - 255)")
plt.ylabel("Jumlah Piksel")
plt.grid(True)

plt.tight_layout()
plt.show()
