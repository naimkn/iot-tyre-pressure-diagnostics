"""Real-time IoT vibration acquisition, historical query API, and Flask dashboard.

Interfaces four MPU-9250 triaxial accelerometers via a TCA9548A I2C multiplexer
on a Raspberry Pi 5, streams live time-domain and FFT data over Socket.IO, logs
timestamped readings to MariaDB, and serves historical queries via REST API.

Set SIMULATION_MODE=true in .env to run locally without Raspberry Pi hardware.

Reference:
    Mat Zain, M. S., & Junoh, A. K. (2026). IoT-Driven Vibration Sensing and
    Decision-Tree Analytics for Multi-Class Tyre Pressure Diagnostics.
    Advanced and Sustainable Technologies (ASET), 5(1), 244–261.
"""

from __future__ import annotations

import eventlet
eventlet.monkey_patch()

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta
import logging
import math
import os
import time
from typing import Any, Iterator

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO
import numpy as np

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# System configuration
NUM_SENSORS = 4
TCA_ADDR = 0x70
MPU_ADDR = 0x68
I2C_BUS_NUM = 1
SAMPLING_RATE_HZ = float(os.getenv("SAMPLING_RATE_HZ", "10.0"))
WINDOW_SIZE = int(os.getenv("FFT_WINDOW_SIZE", "64"))
SIMULATION_MODE = os.getenv("SIMULATION_MODE", "false").lower() == "true"
ENABLE_DB = os.getenv("ENABLE_DB", "true").lower() == "true" and not SIMULATION_MODE

SENSOR_COLUMNS: dict[int, tuple[str, str, str]] = {
    1: ("S1X", "S1Y", "S1Z"),
    2: ("S2X", "S2Y", "S2Z"),
    3: ("S3X", "S3Y", "S3Z"),
    4: ("S4X", "S4Y", "S4Z"),
}

app = Flask(__name__)
socketio = SocketIO(app, async_mode="eventlet")


class SensorArray:
    """Manages four MPU-9250 sensors through a TCA9548A I2C multiplexer."""

    def __init__(self, simulate: bool = False) -> None:
        self.simulate = simulate
        self.bus: Any = None
        self.sensors: list[Any] = []
        self._sim_step = 0
        self._rng = np.random.default_rng(42)

        if not self.simulate:
            import smbus2
            from mpu9250_jmdev.mpu_9250 import MPU9250
            from mpu9250_jmdev.registers import AFS_2G, AK8963_MODE_C100HZ, GFS_250

            self.bus = smbus2.SMBus(I2C_BUS_NUM)
            for ch in range(NUM_SENSORS):
                self._select_tca_channel(ch)
                sensor = MPU9250()
                sensor.address = MPU_ADDR
                sensor.bus = self.bus
                sensor.gfs = GFS_250
                sensor.afs = AFS_2G
                sensor.mode = AK8963_MODE_C100HZ
                sensor.configure()
                self.sensors.append(sensor)
            logger.info("Initialized %d MPU-9250 sensors via TCA9548A.", NUM_SENSORS)
        else:
            logger.info("Running in SIMULATION_MODE (synthetic vibration signals).")

    def _select_tca_channel(self, channel: int) -> None:
        if not 0 <= channel <= 7:
            raise ValueError(f"TCA9548A channel must be in 0..7, got {channel}.")
        self.bus.write_byte(TCA_ADDR, 1 << channel)
        time.sleep(0.005)

    def read_sensor(self, index: int) -> tuple[float, float, float]:
        """Return (x, y, z) acceleration in g for the requested sensor index."""
        if self.simulate:
            t = self._sim_step / SAMPLING_RATE_HZ
            phase = index * 0.5
            x = float(0.15 * math.sin(2 * math.pi * 1.5 * t + phase) + self._rng.normal(0, 0.05))
            y = float(0.10 * math.cos(2 * math.pi * 2.2 * t + phase) + self._rng.normal(0, 0.05))
            z = float(1.00 + 0.12 * math.sin(2 * math.pi * 3.0 * t + phase) + self._rng.normal(0, 0.05))
            if index == NUM_SENSORS - 1:
                self._sim_step += 1
            return x, y, z

        self._select_tca_channel(index)
        x, y, z = self.sensors[index].readAccelerometerMaster()
        return float(x), float(y), float(z)


def _create_db_connection() -> Any:
    """Open a new MariaDB connection from environment variables."""
    import mysql.connector

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "sensor"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "IOTVIB"),
    )


@contextmanager
def db_cursor() -> Iterator[tuple[Any, Any]]:
    """Context manager providing an isolated MariaDB connection and cursor."""
    conn = _create_db_connection()
    cursor = conn.cursor()
    try:
        yield conn, cursor
    finally:
        cursor.close()
        conn.close()


def compute_fft(
    signal: list[float] | deque[float],
    fs: float = SAMPLING_RATE_HZ,
    remove_dc: bool = False,
) -> tuple[list[float], list[float]]:
    """Compute single-sided FFT magnitude spectrum for a 1D signal window."""
    arr = np.asarray(signal, dtype=np.float64)
    n = len(arr)
    if n < 8:
        return [], []
    if remove_dc:
        arr = arr - np.mean(arr)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mags = np.abs(np.fft.rfft(arr)) / n
    return freqs.tolist(), mags.tolist()


def moving_average(data: list[float], window_size: int = 5) -> list[float]:
    """Compute a valid-mode moving average for time-domain smoothing."""
    if len(data) < window_size:
        return []
    kernel = np.ones(window_size, dtype=np.float64) / window_size
    return np.convolve(np.asarray(data, dtype=np.float64), kernel, mode="valid").tolist()


def _generate_simulated_history(
    sensor_num: int,
    n_samples: int = 128,
) -> tuple[list[str], list[float], list[float], list[float]]:
    """Generate synthetic historical records when running without MariaDB."""
    rng = np.random.default_rng(sensor_num)
    base_time = datetime.now() - timedelta(seconds=n_samples / SAMPLING_RATE_HZ)
    timestamps: list[str] = []
    x_vals, y_vals, z_vals = [], [], []
    phase = (sensor_num - 1) * 0.5

    for k in range(n_samples):
        t = k / SAMPLING_RATE_HZ
        timestamps.append((base_time + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
        x_vals.append(float(0.15 * math.sin(2 * math.pi * 1.5 * t + phase) + rng.normal(0, 0.05)))
        y_vals.append(float(0.10 * math.cos(2 * math.pi * 2.2 * t + phase) + rng.normal(0, 0.05)))
        z_vals.append(float(1.00 + 0.12 * math.sin(2 * math.pi * 3.0 * t + phase) + rng.normal(0, 0.05)))

    return timestamps, x_vals, y_vals, z_vals


# Page routes
@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/fft")
def fft_view() -> str:
    return render_template("fft.html")


@app.route("/ffttd")
def fft_td_view() -> str:
    return render_template("ffttd.html")


@app.route("/recorddata")
def record_data_view() -> str:
    return render_template("recorddata.html")


@app.route("/readdatabytype")
def read_data_by_type_view() -> str:
    return render_template("readDataByType.html")


# Historical data REST API
@app.route("/api/recorddata")
def api_record_data() -> Any:
    raw_sensor = request.args.get("sensor")
    start = request.args.get("start")
    end = request.args.get("end")
    mode = request.args.get("mode", "raw").lower()

    try:
        sensor_num = int(raw_sensor) if raw_sensor is not None else -1
    except ValueError:
        return jsonify({"error": "Parameter 'sensor' must be an integer between 1 and 4."}), 400

    if sensor_num not in SENSOR_COLUMNS:
        return jsonify({"error": "Parameter 'sensor' must be between 1 and 4."}), 400
    if mode not in {"raw", "fft", "td"}:
        return jsonify({"error": "Parameter 'mode' must be 'raw', 'fft', or 'td'."}), 400

    if ENABLE_DB:
        if not start or not end:
            return jsonify({"error": "Parameters 'start' and 'end' are required."}), 400

        x_col, y_col, z_col = SENSOR_COLUMNS[sensor_num]
        query = f"""
            SELECT timestamp, {x_col}, {y_col}, {z_col}
            FROM sensor_data
            WHERE timestamp BETWEEN %s AND %s
            ORDER BY timestamp ASC
        """
        try:
            with db_cursor() as (_, cursor):
                cursor.execute(query, (start, end))
                rows = cursor.fetchall()
        except Exception as exc:
            logger.error("Database query error: %s", exc)
            return jsonify({"error": "Failed to retrieve sensor records."}), 500

        timestamps = [row[0].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] for row in rows]
        x_vals = [float(row[1]) for row in rows]
        y_vals = [float(row[2]) for row in rows]
        z_vals = [float(row[3]) for row in rows]
    else:
        timestamps, x_vals, y_vals, z_vals = _generate_simulated_history(sensor_num)

    if mode == "fft":
        freqs, x_fft = compute_fft(x_vals, fs=SAMPLING_RATE_HZ)
        _, y_fft = compute_fft(y_vals, fs=SAMPLING_RATE_HZ)
        _, z_fft = compute_fft(z_vals, fs=SAMPLING_RATE_HZ)
        return jsonify(
            {
                "timestamps": [f"{f:.2f} Hz" for f in freqs],
                "x": x_fft,
                "y": y_fft,
                "z": z_fft,
            }
        )

    if mode == "td":
        td_x = moving_average(x_vals, window_size=5)
        td_y = moving_average(y_vals, window_size=5)
        td_z = moving_average(z_vals, window_size=5)
        td_labels = timestamps[-len(td_x) :] if td_x else []
        return jsonify({"timestamps": td_labels, "x": td_x, "y": td_y, "z": td_z})

    return jsonify({"timestamps": timestamps, "x": x_vals, "y": y_vals, "z": z_vals})


# Background sensor polling and logging loop
def read_sensor_loop() -> None:
    """Continuously poll sensors, emit Socket.IO streams, and log to MariaDB."""
    sensor_array = SensorArray(simulate=SIMULATION_MODE)
    db_conn, db_cur = None, None
    if ENABLE_DB:
        db_conn = _create_db_connection()
        db_cur = db_conn.cursor()
        logger.info("Background logger connected to MariaDB.")

    accel_buffers = [
        [deque(maxlen=WINDOW_SIZE) for _ in range(3)]
        for _ in range(NUM_SENSORS)
    ]

    insert_sql = """
        INSERT INTO sensor_data (
            timestamp, S1X, S1Y, S1Z, S2X, S2Y, S2Z,
            S3X, S3Y, S3Z, S4X, S4Y, S4Z
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    sample_interval = 1.0 / SAMPLING_RATE_HZ

    while True:
        loop_start = time.monotonic()
        data_row: dict[str, float] = {}

        for i in range(NUM_SENSORS):
            x, y, z = sensor_array.read_sensor(i)
            logger.debug("Sensor %d -> X: %.4f, Y: %.4f, Z: %.4f", i + 1, x, y, z)

            payload = {"x": x, "y": y, "z": z}
            socketio.emit(f"accel_data_{i}", payload)
            socketio.emit(f"td_data_{i}", payload)

            accel_buffers[i][0].append(x)
            accel_buffers[i][1].append(y)
            accel_buffers[i][2].append(z)

            data_row[f"S{i + 1}X"] = x
            data_row[f"S{i + 1}Y"] = y
            data_row[f"S{i + 1}Z"] = z

            if len(accel_buffers[i][0]) == WINDOW_SIZE:
                freqs, mag_x = compute_fft(accel_buffers[i][0], fs=SAMPLING_RATE_HZ)
                _, mag_y = compute_fft(accel_buffers[i][1], fs=SAMPLING_RATE_HZ)
                _, mag_z = compute_fft(accel_buffers[i][2], fs=SAMPLING_RATE_HZ)
                socketio.emit(
                    f"fft_data_{i}",
                    {"freqs": freqs, "x": mag_x, "y": mag_y, "z": mag_z},
                )

        if db_conn is not None and db_cur is not None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            values = (
                timestamp,
                data_row["S1X"], data_row["S1Y"], data_row["S1Z"],
                data_row["S2X"], data_row["S2Y"], data_row["S2Z"],
                data_row["S3X"], data_row["S3Y"], data_row["S3Z"],
                data_row["S4X"], data_row["S4Y"], data_row["S4Z"],
            )
            try:
                db_cur.execute(insert_sql, values)
                db_conn.commit()
            except Exception as exc:
                logger.error("Database insert error: %s", exc)
                db_conn.rollback()

        elapsed = time.monotonic() - loop_start
        socketio.sleep(max(0.0, sample_interval - elapsed))


@socketio.on("connect")
def handle_connect() -> None:
    logger.info("Dashboard client connected.")


if __name__ == "__main__":
    socketio.start_background_task(target=read_sensor_loop)
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    socketio.run(app, host=host, port=port)