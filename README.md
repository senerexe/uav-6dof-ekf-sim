# 6-DOF UAV Flight Simulator & 15-State Error-State Kalman Filter (ESKF)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Pure_Math-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Avionics](https://img.shields.io/badge/Domain-Avionics_%2F_GNC-0d9488?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-Passing-238636?style=for-the-badge)

Sıfırdan saf **Python + NumPy** ile geliştirilmiş; **6 Serbestlik Dereceli (6-DOF) İHA Uçuş Dinamiği Simülatörü**, **Kademeli PID Otopilot**, çok hızlı (multi-rate) aviyonik sensör modelleri (`MPU6050`, `BMP280`, `NEO-6M GPS`, `Manyetometre`), **15 Durumlu Error-State Extended Kalman Filter (ESKF)** durum kestirim motoru ve **canlı etkileşimli 3D Aviyonik HUD arayüzü**.

> Gerçek uçuş kontrol yazılımlarında (**PX4 ECL EKF2 / ArduPilot EKF3**) kullanılan kuaterniyon tabanlı Error-State Kalman Filtresi (ESKF) mimarisini, donanım bağımsız olarak GNC (Güdüm, Navigasyon ve Kontrol) prensipleriyle simüle ve doğrular.

---

## Öne Çıkan Özellikler

- **Canlı Etkileşimli 3D Aviyonik Arayüzü (`gui_3d.py`):**
  - Fareyle her açıdan döndürülebilen gerçek zamanlı 3D Quadrotor ve yörünge görünümü (Gerçek Yörünge, ESKF Kestirimi, Ham GPS)
  - Canlı **Yapay Ufuk (Artificial Horizon / PFD)** göstergesi
  - Anlık **ESKF 3D Hata & ±3σ Kovaryans** grafiği ve dijital telemetri paneli (`Roll/Pitch/Yaw`, hız, irtifa, çevrimiçi IMU bias kestirimi)
  - Uçuş ortasında tek tıkla **GPS Kesme / Geri Açma (`Cut GPS`)**, **Rüzgar Aç/Kapa**, **Hız Ayarı** ve **Senaryo Değiştirme**
- **6-DOF Katı Cisim Dinamiği (`src/dynamics.py`):**
  - ENU (East-North-Up) dünya & FLU (Forward-Left-Up) gövde eksenlerinde Newton-Euler hareket denklemleri
  - **4. Derece Runge-Kutta (RK4)** sayısal integrasyonu, X-tipi motor mikseri, 1. derece BLDC/ESC itki gecikmesi, aerodinamik sürüklenme ve rüzgar/sağanak (gust) bozucusu
- **Kademeli PID Otopilot (`src/controller.py`):**
  - Konum → Yönelim (Roll/Pitch/Yaw) → Açısal Hız (Rate) 3 katmanlı kontrol döngüsü
  - 3 uçuş senaryosu: `helix` (tırmanan helis), `figure8` (8-çizme manevrası), `hover_gust` (rüzgar altında askıda kalma)
- **Çok Hızlı Aviyonik Sensör Suite'i (`src/sensors.py`):**
  - **200 Hz IMU (`MPU6050`):** Sürekli gürültü yoğunluğu + başlangıç turn-on bias'ı + Random Walk sürüklenmesi
  - **50 Hz Barometre (`BMP280`):** İrtifa ölçümü
  - **25 Hz 3-Eksen Manyetometre:** Türkiye manyetik eğim açısına (~57°) uygun yer manyetik alan vektörü
  - **5 Hz GPS (`NEO-6M`):** 3D konum + hız ölçümü ve **`12s – 18s` GPS Kesintisi (GPS-Denied)** testi
- **15 Durumlu ESKF Motoru (`src/ekf.py`):**
  - Nominal durum: $x = [p, v, q, b_a, b_g]^T \in \mathbb{R}^{16}$, Hata durumu: $\delta x = [\delta p, \delta v, \delta\theta, \delta b_a, \delta b_g]^T \in \mathbb{R}^{15}$
  - Gimbal-lock'sız kuaterniyon kinematiği (Joan Solà 2017 formülasyonu)
  - Sayısal kararlılık için **Joseph-form kovaryans güncellemesi**, **Mahalanobis aykırı değer kapısı** ve sıfır başlangıç tahminiyle **çevrimiçi IMU bias kestirimi**
  - Kıyaslama için açık çevrim **Ham IMU Dead-Reckoning** referansı

---

## Proje Yapısı

```text
uav-6dof-ekf-sim/
├── gui_3d.py                      # Canlı etkileşimli 3D Aviyonik HUD & GPS kesintisi arayüzü
├── main.py                        # CLI benchmark çalıştırıcı (metrik raporu, PNG grafikler, GIF, CSV)
├── requirements.txt
├── src/
│   ├── math_utils.py              # Kuaterniyon cebiri, ZYX Euler, dönüşüm matrisleri, [v]_x
│   ├── dynamics.py                # 6-DOF Newton-Euler quadrotor dinamiği (RK4 + rüzgar)
│   ├── controller.py              # Kademeli PID otopilot & 3D yörünge üreteci
│   ├── sensors.py                 # MPU6050, BMP280, Magnetometer, NEO-6M GPS + GPS kesintisi
│   ├── ekf.py                     # 15-State Error-State Kalman Filter (ESKF) + IMU Dead-Reckoning
│   ├── metrics.py                 # RMSE, ±3σ tutarlılık analizi & CSV telemetri kaydı
│   └── visualizer.py              # Koyu aviyonik temalı grafikler & 3D quadrotor GIF animasyonu
├── tests/
│   └── test_ekf_and_dynamics.py   # Birim ve entegrasyon testleri
└── outputs/                       # Üretilen grafikler, GIF animasyonu ve CSV uçuş kayıtları
```

---

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/senerexe/uav-6dof-ekf-sim.git
cd uav-6dof-ekf-sim
pip install -r requirements.txt
```

### 1. Canlı 3D Aviyonik Arayüzünü Başlat
```bash
python gui_3d.py
```

### 2. Benchmark Simülasyonu Çalıştır & Grafikleri Üret
```bash
# Varsayılan senaryo (Helix + Rüzgar + 12s–18s GPS Kesintisi)
python main.py

# Diğer senaryolar
python main.py --scenario figure8 --duration 35
python main.py --scenario hover_gust --no-gif
```

### 3. Birim & Entegrasyon Testlerini Çalıştır
```bash
python -m unittest discover -s tests -v
```

---

## Benchmark Sonuçları (`helix`, 30s, Rüzgar + 12s–18s GPS Kesintisi)

| Metrik | 15-State ESKF | Ham GPS (5 Hz) | Ham IMU Dead-Reckoning |
| :--- | :---: | :---: | :---: |
| **3D Konum RMSE** | **0.368 m** *(X: 0.27, Y: 0.24, Z: 0.04)* | 2.789 m | 119.41 m *(son sürüklenme: 276.6 m)* |
| **3D Hız RMSE** | **0.151 m/s** | — | — |
| **Yönelim RMSE (Roll / Pitch / Yaw)** | **0.52° / 0.50° / 0.91°** | — | — |
| **GPS Kesintisi (`12s–18s`) Konum RMSE** | **0.576 m** *(maks. 1.03 m)* | Sinyal Yok | Sürekli Sürüklenme |
| **Çevrimiçi İvmeölçer Bias RMSE** | **0.0073 m/s²** *(sıfır başlangıçtan)* | — | — |
| **Çevrimiçi Jiroskop Bias RMSE** | **0.0853 °/s** *(sıfır başlangıçtan)* | — | — |
| **±3σ Kovaryans Tutarlılığı** | **%100.0 Konum / %100.0 Yönelim** | — | — |

---

## Simülasyon Çıktıları (`outputs/`)

### 3D Uçuş Animasyonu & Yörünge Takibi
![3D Quadrotor Flight Animation](outputs/flight_animation.gif)

![3D Trajectory](outputs/trajectory_3d.png)

### Konum & Hız Kestirim Hataları (±3σ Zarfı ve 12s–18s GPS Kesintisi)
![Position and Velocity Errors](outputs/position_velocity_errors.png)

### Çevrimiçi IMU Bias Yakınsaması & Dead-Reckoning Kıyaslaması
![IMU Bias Convergence](outputs/bias_convergence.png)

![Dead Reckoning vs ESKF](outputs/dead_reckoning_vs_ekf.png)

### Yönelim (Roll / Pitch / Yaw) Takibi ve Hata Analizi
![Attitude and Errors](outputs/attitude_and_errors.png)

---

## Yol Haritası (Donanım Entegrasyonu)

- [x] 6-DOF Quadrotor Newton-Euler dinamiği & RK4 çözücüsü
- [x] Kademeli PID otopilot & 3D yörünge üreteci
- [x] 15-State ESKF & çok hızlı sensör füzyonu + GPS kesintisi testi
- [x] Canlı etkileşimli 3D Aviyonik HUD arayüzü (`gui_3d.py`)
- [ ] **ESP32 + MPU6050 + BMP280** gerçek uçuş bilgisayarı donanım entegrasyonu
- [ ] Gerçek zamanlı seri port / Wi-Fi telemetrili Yer Kontrol İstasyonu (GCS) bağlantısı