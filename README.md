# IoT Vibration Sensing & Decision-Tree Analytics for Tyre Pressure Diagnostics

End-to-end IoT monitoring and interpretable machine learning pipeline for multi-class tyre pressure diagnostics (9 classes: ideal to progressively under-inflated) using four tri-axial accelerometers, FFT spectral analysis, and a Decision Tree classifier.

## Associated Publication
Mohd Saifunnaim bin Mat Zain and Ahmad Kadri bin Junoh (2026). *IoT-Driven Vibration Sensing and Decision-Tree Analytics for Multi-Class Tyre Pressure Diagnostics*. Advanced and Sustainable Technologies (ASET), 5(1), 244–261. DOI : https://doi.org/10.58915/aset.v5i1.3209

## Repository Structure
- `analytics/train_decision_tree.py` — 64-sample (6.4 s) windowing at 10 Hz, time-domain & FFT feature extraction (108 features), stratified cross-validation, and 9-class Decision Tree training.
- `dashboard/app.py` — Raspberry Pi 5 + TCA9548A I²C acquisition server, MariaDB logger, REST query API (`/api/recorddata`), and Flask-SocketIO real-time dashboard (includes hardware-free `SIMULATION_MODE`).
- `dashboard/templates/` — Chart.js web views for live waveforms, FFT spectrum, historical analysis, and real-time classification logs.
- `dashboard/schema.sql` — MariaDB table definition for timestamped 12-channel sensor logs.

## Hardware Architecture
- **Sensors:** 4× MPU-9250 tri-axial accelerometers mounted near FL, FR, RL, and RR wheel wells (`I²C 0x68`).
- **Multiplexer:** TCA9548A (`I²C 0x70`, channels CH0–CH3) connected to Raspberry Pi 5 (`Pin 3 / GPIO 2 SDA`, `Pin 5 / GPIO 3 SCL`).
- **Storage & Remote Access:** MariaDB time-stamped storage + Flask/Chart.js dashboard over Tailscale VPN.

## Quick Start (Laptop / Reviewer Mode — No Hardware Required)

```bash
pip install -r requirements.txt