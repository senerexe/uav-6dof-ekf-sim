# 6-DOF UAV Flight Simulator & 15-State Error-State Kalman Filter (ESKF)

Sıfırdan saf **Python + NumPy** ile geliştirilmiş, **6 Serbestlik Dereceli (6-DOF) İHA Uçuş Dinamiği Simülatörü**, **Kademeli PID Otopilot**, gerçekçi aviyonik sensör suite'i (`MPU6050`, `BMP280`, `NEO-6M GPS`, `Manyetometre`) ve **15 Durumlu Error-State Extended Kalman Filter (ESKF)** durum kestirim motoru.

> Bu proje, gerçek uçuş kontrol yazılımlarında (**PX4 ECL EKF2 / ArduPilot EKF3**) kullanılan kuaterniyon tabanlı Error-State Kalman Filtresi (ESKF) mimarisini, donanım bağımsız olarak GNC (Güdüm, Navigasyon ve Kontrol) prensipleriyle simüle ve doğrular.

---

## Öne Çıkan Mühendislik Özellikleri

- **6-DOF Katı Cisim Dinamiği (`src/dynamics.py`):**
  - ENU (East-North-Up) dünya ekseni & FLU (Forward-Left-Up) gövde ekseni Newton-Euler hareket denklemleri
  - **4. Derece Runge-Kutta (RK4)** sayısal integrasyonu
  - X-tipi quadrotor motor mikseri, 1. derece BLDC/ESC itki gecikmesi, aerodinamik sürüklenme ve rüzgar/sağanak (gust) bozucusu
- **Kademeli PID Otopilot (`src/controller.py`):**
  - Konum → Yönelim (Roll/Pitch/Yaw) → Açısal Hız (Rate) kademeli kontrol döngüsü
  - 3 farklı uçuş senaryosu: `helix` (tırmanan helis), `figure8` (8-çizme manevrası), `hover_gust` (rüzgar altında askıda kalma)
- **Çok Hızlı (Multi-Rate) Gerçekçi Aviyonik Sensör Suite'i (`src/sensors.py`):**
  - **200 Hz IMU (`MPU6050`):** Sürekli gürültü yoğunluğu + başlangıç bias'ı + Random Walk bias sürüklenmesi
  - **50 Hz Barometre (`BMP280`):** İrtifa ölçümü
  - **25 Hz 3-Eksen Manyetometre:** Türkiye manyetik eğim açısına (~57°) uygun yer manyetik alan vektörü
  - **5 Hz GPS (`NEO-6M`):** Konum + hız ölçümü ve **`12s – 18s` arası kasıtlı GPS Kesintisi (GPS-Denied) testi**
- **15 Durumlu ESKF Motoru (`src/ekf.py`):**
  - Nominal durum: $x = [p, v, q, b_a, b_g]^T \in \mathbb{R}^{16}$, Hata durumu: $\delta x = [\delta p, \delta v, \delta\theta, \delta b_a, \delta b_g]^T \in \mathbb{R}^{15}$
  - Gimbal-lock'sız kuaterniyon kinematiği (Joan Solà 2017 formülasyonu)
  - Sayısal kararlılık için **Joseph-form kovaryans güncellemesi**, **Mahalanobis aykırı değer kapısı (outlier gating)** ve **çevrimiçi IMU bias kestirimi**
  - Kıyaslama için açık çevrim **Ham IMU Dead-Reckoning** referansı
- **Görselleştirme & Telemetri Kaydı (`src/visualizer.py`, `src/metrics.py`):**
  - $\pm 3\sigma$ kovaryans zarflı konum, hız, yönelim ve bias yakınsama grafikleri
  - 3D uçuş animasyonu (`.gif`) ve Yer Kontrol İstasyonu (GCS) tekrar oynatma uyumlu `flight_log.csv` çıktısı

---

## Proje Mimarisi

```text
uav-6dof-ekf-sim/
├── main.py                        # CLI giriş noktası (senaryo seçimi, metrik raporu, grafik & GIF üretimi)
├── requirements.txt
├── src/
│   ├── math_utils.py              # Kuaterniyon, ZYX Euler, dönüşüm matrisleri, [v]_x
│   ├── dynamics.py                # 6-DOF Newton-Euler quadrotor dinamiği (RK4 + rüzgar)
│   ├── controller.py              # Kademeli PID otopilot & 3D yörünge üreteci
│   ├── sensors.py                 # MPU6050, BMP280, Magnetometer, NEO-6M GPS + GPS kesintisi
│   ├── ekf.py                     # 15-State Error-State Kalman Filter (ESKF) + IMU Dead-Reckoning
│   ├── metrics.py                 # RMSE, 3-sigma tutarlılık analizi & CSV telemetri kaydı
│   └── visualizer.py              # Aviyonik koyu temalı grafikler & 3D quadrotor GIF animasyonu
├── tests/
│   └── test_ekf_and_dynamics.py   # Birim ve entegrasyon testleri
└── outputs/                       # Üretilen grafikler, GIF ve CSV uçuş kayıtları
```

---

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

# Varsayılan senaryo (Helix + Rüzgar + 12s-18s GPS Kesintisi)
python main.py

# Diğer uçuş senaryoları
python main.py --scenario figure8 --duration 35
python main.py --scenario hover_gust --no-gif

# Birim ve entegrasyon testlerini çalıştırma
python -m unittest discover -s tests -v
```

---

## Örnek Benchmark Sonuçları (`helix`, 30s, Rüzgar + 12s–18s GPS Kesintisi)

| Metrik | 15-State ESKF | Ham GPS (5 Hz) | Ham IMU Dead-Reckoning |
| :--- | :---: | :---: | :---: |
| **3D Konum RMSE** | **0.368 m** *(X: 0.27, Y: 0.24, Z: 0.04)* | 2.789 m | 119.41 m *(son sürüklenme: 276.6 m)* |
| **3D Hız RMSE** | **0.151 m/s** | — | — |
| **Yönelim RMSE (Roll / Pitch / Yaw)** | **0.52° / 0.50° / 0.91°** | — | — |
| **GPS Kesintisi (12s–18s) Konum RMSE** | **0.576 m** *(maks. 1.03 m)* | Sinyal Yok | Sürekli Sürüklenme |
| **Çevrimiçi İvmeölçer Bias RMSE** | **0.0073 m/s²** *(sıfır başlangıçtan)* | — | — |
| **Çevrimiçi Jiroskop Bias RMSE** | **0.0853 °/s** *(sıfır başlangıçtan)* | — | — |
| **$\pm 3\sigma$ Kovaryans Tutarlılığı** | **%100.0 Konum / %100.0 Yönelim** | — | — |

---

## Çıktı Görselleri (`outputs/`)

### 3D Uçuş Animasyonu & Yörünge Takibi
![3D Quadrotor Flight Animation](outputs/flight_animation.gif)

![3D Trajectory](outputs/trajectory_3d.png)

### Konum & Hız Hataları ($\pm 3\sigma$ Zarfı ve 12s–18s GPS Kesintisi)
![Position and Velocity Errors](outputs/position_velocity_errors.png)

### Çevrimiçi IMU Bias Yakınsaması & Dead-Reckoning Kıyaslaması
![IMU Bias Convergence](outputs/bias_convergence.png)

![Dead Reckoning vs ESKF](outputs/dead_reckoning_vs_ekf.png)

### Yönelim (Roll / Pitch / Yaw) Takibi ve Hata Analizi
![Attitude and Errors](outputs/attitude_and_errors.png)

---

## Gelecek Aşama (Donanım Entegrasyonu)

Bu repodaki ESKF ve telemetri mimarisi, bir sonraki aşamada **ESP32 + MPU6050 + BMP280** uçuş bilgisayarı ve **Python/PyQt6 Yer Kontrol İstasyonu (GCS)** projesine doğrudan entegre edilecek şekilde tasarlanmıştır.
