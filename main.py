import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# =====================================================
# MEMBACA DATASET
# =====================================================

df = pd.read_csv("StudentPerformanceFactors.csv")

print("===== DATASET BERHASIL DIBACA =====")
print(df.head())

# =====================================================
# MEMILIH VARIABEL
# =====================================================

X = df[['Sleep_Hours', 'Hours_Studied', 'Attendance']]
y = df['Exam_Score']

# =====================================================
# STATISTIK DESKRIPTIF
# =====================================================

print("\n===== STATISTIK DESKRIPTIF =====")
print(X.describe())

print("\n===== NILAI UJIAN =====")
print(y.describe())

# =====================================================
# GRAFIK 1
# DURASI TIDUR VS NILAI
# =====================================================

plt.figure(figsize=(8,5))
plt.scatter(df['Sleep_Hours'], df['Exam_Score'])
plt.title("Durasi Tidur vs Nilai Ujian")
plt.xlabel("Sleep Hours")
plt.ylabel("Exam Score")
plt.grid(True)
plt.show()

# =====================================================
# GRAFIK 2
# JAM BELAJAR VS NILAI
# =====================================================

plt.figure(figsize=(8,5))
plt.scatter(df['Hours_Studied'], df['Exam_Score'])
plt.title("Jam Belajar vs Nilai Ujian")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.grid(True)
plt.show()

# =====================================================
# GRAFIK 3
# KEHADIRAN VS NILAI
# =====================================================

plt.figure(figsize=(8,5))
plt.scatter(df['Attendance'], df['Exam_Score'])
plt.title("Kehadiran vs Nilai Ujian")
plt.xlabel("Attendance")
plt.ylabel("Exam Score")
plt.grid(True)
plt.show()

# =====================================================
# KORELASI
# =====================================================

print("\n===== KORELASI =====")

korelasi = df[
    [
        'Sleep_Hours',
        'Hours_Studied',
        'Attendance',
        'Exam_Score'
    ]
].corr()

print(korelasi)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# MODEL REGRESI
# =====================================================

model = LinearRegression()

model.fit(X_train, y_train)

# =====================================================
# PERSAMAAN REGRESI
# =====================================================

print("\n===== PERSAMAAN REGRESI =====")

print("Intercept =", model.intercept_)

for nama, nilai in zip(X.columns, model.coef_):
    print(nama, "=", nilai)

# =====================================================
# PREDIKSI
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# EVALUASI
# =====================================================

r2 = r2_score(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

print("\n===== EVALUASI MODEL =====")

print("R² =", r2)

print("MSE =", mse)

# =====================================================
# GRAFIK AKTUAL VS PREDIKSI
# =====================================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.title("Aktual vs Prediksi")

plt.xlabel("Nilai Aktual")

plt.ylabel("Nilai Prediksi")

plt.grid(True)

plt.show()

# =====================================================
# PREDIKSI MAHASISWA BARU
# =====================================================

data_baru = pd.DataFrame({
    'Sleep_Hours':[7],
    'Hours_Studied':[6],
    'Attendance':[90]
})

hasil = model.predict(data_baru)

print("\n===== PREDIKSI MAHASISWA BARU =====")

print("Nilai Prediksi =", round(hasil[0],2))