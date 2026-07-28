from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import msvcrt
except ImportError:
    msvcrt = None

try:
    import serial
    from serial import SerialException
except ImportError as exc:
    raise SystemExit(
        "Falta pyserial. Instala dependencias con: python -m pip install pyserial"
    ) from exc

try:
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
    from brainflow.data_filter import DataFilter, FilterTypes, NoiseTypes
except ImportError as exc:
    raise SystemExit(
        "Falta BrainFlow. Instala dependencias con: python -m pip install brainflow numpy pyserial"
    ) from exc


COMMAND_LABELS = {
    "blink": "adelante",
    "jaw_clench": "atras",
    "left_wink": "izquierda",
    "right_wink": "derecha",
}

DISPLAY_ORDER = ("blink", "jaw_clench", "left_wink", "right_wink")

CAR_COMMANDS = {
    "blink": "F",
    "jaw_clench": "B",
    "left_wink": "L",
    "right_wink": "R",
}

BOARD_CHOICES = {
    "cyton": BoardIds.CYTON_BOARD.value,
    "daisy": BoardIds.CYTON_DAISY_BOARD.value,
    "ganglion": BoardIds.GANGLION_BOARD.value,
    "synthetic": BoardIds.SYNTHETIC_BOARD.value,
}

DEFAULT_CALIBRATION_FILE = Path(__file__).with_name("ultracortex_calibration.json")
DEFAULT_CAR_BAUDRATE = 9600
CAR_STOP_COMMAND = "X"
CAR_BOOT_WAIT_SECONDS = 2.5
CAR_COMMAND_INTERVAL = 0.08


@dataclass
class CalibrationProfile:
    created_at: str
    board_name: str
    sampling_rate: int
    window_seconds: float
    front_left_channel: int
    front_right_channel: int
    thresholds: dict[str, float]
    rest_peaks: dict[str, float]
    rest_profile: dict[str, float]
    gesture_peaks: dict[str, float]
    class_profiles: dict[str, dict[str, float]]

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationProfile":
        return cls(
            created_at=str(data["created_at"]),
            board_name=str(data["board_name"]),
            sampling_rate=int(data["sampling_rate"]),
            window_seconds=float(data["window_seconds"]),
            front_left_channel=int(data["front_left_channel"]),
            front_right_channel=int(data["front_right_channel"]),
            thresholds={key: float(value) for key, value in data["thresholds"].items()},
            rest_peaks={key: float(value) for key, value in data["rest_peaks"].items()},
            rest_profile={
                key: float(value)
                for key, value in data.get("rest_profile", data["rest_peaks"]).items()
            },
            gesture_peaks={key: float(value) for key, value in data["gesture_peaks"].items()},
            class_profiles={
                gesture: {key: float(value) for key, value in profile.items()}
                for gesture, profile in data.get("class_profiles", {}).items()
            },
        )


class GestureDetector:
    def __init__(
        self,
        board: BoardShim,
        board_id: int,
        *,
        front_left_channel: int,
        front_right_channel: int,
        line_noise_hz: int,
        window_seconds: float,
    ) -> None:
        self.board = board
        self.board_id = board_id
        self.sampling_rate = BoardShim.get_sampling_rate(board_id)
        self.eeg_rows = BoardShim.get_eeg_channels(board_id)
        if len(self.eeg_rows) < 2:
            raise ValueError("La placa no expone al menos 2 canales EEG.")

        self.front_left_offset = self._validate_channel_index(front_left_channel)
        self.front_right_offset = self._validate_channel_index(front_right_channel)
        self.front_left_row = self.eeg_rows[self.front_left_offset]
        self.front_right_row = self.eeg_rows[self.front_right_offset]
        self.window_seconds = window_seconds
        self.window_samples = max(64, int(self.sampling_rate * window_seconds))
        self.noise_type = NoiseTypes.SIXTY.value if line_noise_hz == 60 else NoiseTypes.FIFTY.value

    def _validate_channel_index(self, logical_channel: int) -> int:
        if logical_channel < 1 or logical_channel > len(self.eeg_rows):
            raise ValueError(
                f"Canal {logical_channel} invalido. Debe estar entre 1 y {len(self.eeg_rows)}."
            )
        return logical_channel - 1

    def read_features(self) -> dict[str, float] | None:
        data = self.board.get_current_board_data(self.window_samples)
        if data.shape[1] < self.window_samples:
            return None

        eeg_window = np.vstack(
            [data[row, -self.window_samples :].astype(np.float64, copy=True) for row in self.eeg_rows]
        )

        low_band = eeg_window.copy()
        high_band = eeg_window.copy()

        for channel_index in range(low_band.shape[0]):
            low_band[channel_index] -= np.mean(low_band[channel_index])
            high_band[channel_index] -= np.mean(high_band[channel_index])

            DataFilter.remove_environmental_noise(
                low_band[channel_index], self.sampling_rate, self.noise_type
            )
            DataFilter.remove_environmental_noise(
                high_band[channel_index], self.sampling_rate, self.noise_type
            )

            DataFilter.perform_bandpass(
                low_band[channel_index],
                self.sampling_rate,
                0.5,
                12.0,
                4,
                FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
                0.0,
            )
            DataFilter.perform_bandpass(
                high_band[channel_index],
                self.sampling_rate,
                20.0,
                45.0,
                4,
                FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
                0.0,
            )

        front_left = low_band[self.front_left_offset]
        front_right = low_band[self.front_right_offset]

        left_span = robust_span(front_left)
        right_span = robust_span(front_right)
        asymmetry = abs(left_span - right_span) / max(left_span, right_span, 1e-6)

        blink_score = min(left_span, right_span) * max(0.0, 1.0 - asymmetry)
        left_wink_score = max(left_span - right_span, 0.0)
        right_wink_score = max(right_span - left_span, 0.0)
        jaw_score = float(np.median(np.sqrt(np.mean(high_band**2, axis=1))))

        return {
            "blink": float(blink_score),
            "left_wink": float(left_wink_score),
            "right_wink": float(right_wink_score),
            "jaw_clench": float(jaw_score),
            "front_left_span": float(left_span),
            "front_right_span": float(right_span),
        }


class CarController:
    def __init__(
        self,
        *,
        port: str,
        baudrate: int,
        movement_seconds: float,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.movement_seconds = movement_seconds
        self.arduino: serial.Serial | None = None
        self.last_command = ""
        self.last_sent_at = 0.0
        self.stop_at: float | None = None
        self.current_label = "parado"

    def connect(self) -> None:
        try:
            self.arduino = serial.Serial(self.port, self.baudrate, timeout=0.1)
        except SerialException as exc:
            raise RuntimeError(f"No se pudo abrir el puerto del carro {self.port}: {exc}") from exc

        time.sleep(CAR_BOOT_WAIT_SECONDS)
        self.arduino.reset_input_buffer()
        self.send_command(CAR_STOP_COMMAND)
        print(f"Carro conectado en {self.port} a {self.baudrate} baudios.")

    def send_command(self, command: str) -> None:
        if self.arduino is None:
            raise RuntimeError("El carro no esta conectado.")

        now = time.monotonic()
        if command != self.last_command or (now - self.last_sent_at) >= CAR_COMMAND_INTERVAL:
            self.arduino.write(command.encode("ascii"))
            self.last_command = command
            self.last_sent_at = now

    def trigger_movement(self, gesture_name: str) -> None:
        label = COMMAND_LABELS[gesture_name]
        command = CAR_COMMANDS[gesture_name]
        self.send_command(command)
        self.stop_at = time.monotonic() + self.movement_seconds
        self.current_label = label
        print(f"[{time.strftime('%H:%M:%S')}] CARRO -> {label} ({command})")

    def stop(self) -> None:
        if self.arduino is None:
            return
        self.send_command(CAR_STOP_COMMAND)
        self.stop_at = None
        self.current_label = "parado"

    def update(self) -> None:
        if self.stop_at is None:
            return
        if time.monotonic() >= self.stop_at:
            self.stop()

    def close(self) -> None:
        if self.arduino is None:
            return

        try:
            self.stop()
            time.sleep(0.1)
        finally:
            self.arduino.close()
            self.arduino = None


def robust_span(signal: np.ndarray) -> float:
    return float(np.percentile(signal, 95) - np.percentile(signal, 5))


def summarize_feature_set(
    samples: list[dict[str, float]],
    *,
    percentile: float,
) -> dict[str, float]:
    return {
        key: summarize_block(samples, key, percentile)
        for key in DISPLAY_ORDER
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detector base para Ultracortex/OpenBCI. "
            "Calibra 4 gestos y luego muestra detecciones en vivo."
        )
    )
    parser.add_argument(
        "--board",
        choices=sorted(BOARD_CHOICES),
        default="cyton",
        help="Tipo de placa OpenBCI conectada al Ultracortex.",
    )
    parser.add_argument(
        "--port",
        help="Puerto serie, por ejemplo COM3. Para Cyton/Daisy/Ganglion por dongle suele ser obligatorio.",
    )
    parser.add_argument(
        "--car-port",
        help=(
            "Puerto serie del Arduino del carro, por ejemplo COM7. "
            "Si no se indica, el script solo detecta y no mueve el carro."
        ),
    )
    parser.add_argument(
        "--car-baudrate",
        type=int,
        default=DEFAULT_CAR_BAUDRATE,
        help="Baudios del Arduino del carro.",
    )
    parser.add_argument(
        "--movement-seconds",
        type=float,
        default=0.60,
        help="Cuanto tiempo mover el carro por cada deteccion.",
    )
    parser.add_argument(
        "--front-left-channel",
        type=int,
        default=1,
        help="Canal logico frontal izquierdo. En el montaje OpenBCI por defecto es 1 (Fp1).",
    )
    parser.add_argument(
        "--front-right-channel",
        type=int,
        default=2,
        help="Canal logico frontal derecho. En el montaje OpenBCI por defecto es 2 (Fp2).",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=0.45,
        help="Tamano de ventana para calcular features. Baja este valor si quieres mas respuesta en vivo.",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=0.9,
        help="Tiempo minimo entre detecciones consecutivas.",
    )
    parser.add_argument(
        "--status-every",
        type=float,
        default=0.5,
        help="Cada cuantos segundos imprimir el estado de los scores.",
    )
    parser.add_argument(
        "--threshold-scale",
        type=float,
        default=0.30,
        help=(
            "Que tan cerca del gesto calibrado poner el threshold. "
            "Mas bajo = mas sensible. Si no detecta, prueba 0.25. Si detecta de mas, sube a 0.4."
        ),
    )
    parser.add_argument(
        "--training-seconds",
        type=float,
        default=10.0,
        help="Duracion de cada bloque de entrenamiento y reposo durante la calibracion.",
    )
    parser.add_argument(
        "--training-rounds",
        type=int,
        default=1,
        help="Cuantas rondas completas de entrenamiento hacer por comando.",
    )
    parser.add_argument(
        "--break-seconds",
        type=float,
        default=4.0,
        help="Pausa entre bloques de entrenamiento para que puedas cambiar de gesto.",
    )
    parser.add_argument(
        "--line-noise",
        type=int,
        choices=(50, 60),
        default=60,
        help="Frecuencia de red electrica para el notch.",
    )
    parser.add_argument(
        "--min-activation-ratio",
        type=float,
        default=1.0,
        help="Sensibilidad minima para aceptar una deteccion. Sube a 1.1 o 1.2 si hay falsos positivos.",
    )
    parser.add_argument(
        "--decision-margin",
        type=float,
        default=0.08,
        help="Separacion minima entre la mejor clase y la segunda para aceptar la deteccion.",
    )
    parser.add_argument(
        "--calibration-file",
        default=str(DEFAULT_CALIBRATION_FILE),
        help="Archivo JSON donde guardar o leer la calibracion.",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Forzar nueva calibracion aunque ya exista un JSON guardado.",
    )
    return parser.parse_args()


def build_params(args: argparse.Namespace) -> BrainFlowInputParams:
    params = BrainFlowInputParams()
    board_id = BOARD_CHOICES[args.board]
    if board_id != BoardIds.SYNTHETIC_BOARD.value:
        params.serial_port = resolve_serial_port(args.port)
    return params


def resolve_serial_port(cli_port: str | None) -> str:
    if cli_port:
        return cli_port

    candidates = find_openbci_ports()
    if len(candidates) == 1:
        device, description = candidates[0]
        print(f"Puerto detectado automaticamente: {device} ({description})")
        return device

    if not candidates:
        raise SystemExit(
            "No se pudo detectar el puerto del casco. Ejecuta de nuevo con --port COMx."
        )

    formatted = ", ".join(f"{device} ({description})" for device, description in candidates)
    raise SystemExit(
        "Hay varios puertos posibles. Ejecuta de nuevo con --port COMx.\n"
        f"Puertos detectados: {formatted}"
    )


def find_openbci_ports() -> list[tuple[str, str]]:
    try:
        from serial.tools import list_ports
    except ImportError:
        return []

    ranked_ports: list[tuple[int, str, str]] = []
    for port in list_ports.comports():
        description = port.description or ""
        manufacturer = port.manufacturer or ""
        haystack = f"{port.device} {description} {manufacturer}".lower()
        score = 0
        for token in ("openbci", "rfduino", "silicon labs", "cp210", "usb serial", "ftdi"):
            if token in haystack:
                score += 1
        if score > 0:
            ranked_ports.append((score, port.device, description))

    ranked_ports.sort(key=lambda item: (-item[0], item[1]))
    return [(device, description) for _, device, description in ranked_ports]


def collect_feature_block(
    detector: GestureDetector,
    *,
    duration_seconds: float,
    caption: str,
    sample_interval_seconds: float = 0.08,
) -> list[dict[str, float]]:
    print("")
    print(caption)
    deadline = time.monotonic() + duration_seconds
    samples: list[dict[str, float]] = []
    last_second = None

    while time.monotonic() < deadline:
        remaining = max(0, int(deadline - time.monotonic()) + 1)
        if remaining != last_second:
            print(f"  {remaining}s restantes...", flush=True)
            last_second = remaining

        features = detector.read_features()
        if features is not None:
            samples.append(features)
        time.sleep(sample_interval_seconds)

    if not samples:
        raise RuntimeError("No llegaron suficientes muestras desde la placa durante la calibracion.")
    return samples


def wait_transition(seconds: float, caption: str) -> None:
    if seconds <= 0:
        return

    print("")
    print(caption)
    deadline = time.monotonic() + seconds
    last_second = None
    while time.monotonic() < deadline:
        remaining = max(0, int(deadline - time.monotonic()) + 1)
        if remaining != last_second:
            print(f"  Empieza en {remaining}s...", flush=True)
            last_second = remaining
        time.sleep(0.2)


def summarize_block(samples: list[dict[str, float]], key: str, percentile: float) -> float:
    values = [sample[key] for sample in samples]
    return float(np.percentile(values, percentile))


def compute_threshold(
    rest_samples: list[dict[str, float]],
    gesture_samples: list[dict[str, float]],
    key: str,
    *,
    threshold_scale: float,
) -> tuple[float, float, float]:
    rest_values = [sample[key] for sample in rest_samples]
    gesture_peak = summarize_block(gesture_samples, key, 70.0)
    rest_peak = float(np.percentile(rest_values, 95))
    margin = max(gesture_peak - rest_peak, rest_peak * 0.20, 1e-6)
    threshold = rest_peak + threshold_scale * margin
    return threshold, rest_peak, gesture_peak


def run_calibration(
    detector: GestureDetector,
    *,
    board_name: str,
    front_left_channel: int,
    front_right_channel: int,
    calibration_path: Path,
    threshold_scale: float,
    training_seconds: float,
    training_rounds: int,
    break_seconds: float,
) -> CalibrationProfile:
    print("")
    print("=== CALIBRACION ===")
    print("Mantente relajado y con la cabeza lo mas quieta posible.")
    print("Los 4 comandos quedan asi:")
    print("  1. adelante  -> parpadeo fuerte con ambos ojos")
    print("  2. atras     -> apretar la mandibula")
    print("  3. izquierda -> guino izquierdo")
    print("  4. derecha   -> guino derecho")
    print(f"Cada bloque dura {training_seconds:.0f} segundos.")
    print(f"Rondas por comando: {training_rounds}")
    print(f"Pausa entre bloques: {break_seconds:.0f} segundos.")

    rest_samples: list[dict[str, float]] = []
    class_samples = {key: [] for key in DISPLAY_ORDER}

    training_plan = [
        ("blink", "Adelante: haz varios parpadeos fuertes durante la cuenta."),
        ("jaw_clench", "Atras: aprieta y suelta la mandibula varias veces durante la cuenta."),
        ("left_wink", "Izquierda: haz varios guinos izquierdos durante la cuenta."),
        ("right_wink", "Derecha: haz varios guinos derechos durante la cuenta."),
    ]

    for round_number in range(1, training_rounds + 1):
        print("")
        print(f"--- RONDA {round_number}/{training_rounds} ---")
        wait_transition(
            break_seconds,
            "Preparate para reposo.",
        )
        rest_samples.extend(
            collect_feature_block(
                detector,
                duration_seconds=training_seconds,
                caption="Reposo: mira al frente y no hagas gestos.",
            )
        )

        for gesture_name, caption in training_plan:
            wait_transition(
                break_seconds,
                f"Cambia de gesto. Siguiente: {COMMAND_LABELS[gesture_name]}.",
            )
            class_samples[gesture_name].extend(
                collect_feature_block(
                    detector,
                    duration_seconds=training_seconds,
                    caption=caption,
                )
            )

    thresholds: dict[str, float] = {}
    rest_peaks: dict[str, float] = {}
    rest_profile = summarize_feature_set(rest_samples, percentile=50.0)
    gesture_peaks: dict[str, float] = {}
    class_profiles = {
        gesture_name: summarize_feature_set(samples, percentile=65.0)
        for gesture_name, samples in class_samples.items()
    }

    for key, samples in class_samples.items():
        threshold, rest_peak, gesture_peak = compute_threshold(
            rest_samples,
            samples,
            key,
            threshold_scale=threshold_scale,
        )
        thresholds[key] = threshold
        rest_peaks[key] = rest_peak
        gesture_peaks[key] = gesture_peak

    profile = CalibrationProfile(
        created_at=datetime.now(timezone.utc).isoformat(),
        board_name=board_name,
        sampling_rate=detector.sampling_rate,
        window_seconds=detector.window_seconds,
        front_left_channel=front_left_channel,
        front_right_channel=front_right_channel,
        thresholds=thresholds,
        rest_peaks=rest_peaks,
        rest_profile=rest_profile,
        gesture_peaks=gesture_peaks,
        class_profiles=class_profiles,
    )
    calibration_path.write_text(profile.to_json(), encoding="utf-8")

    print("")
    print(f"Calibracion guardada en: {calibration_path}")
    for gesture_name in DISPLAY_ORDER:
        print(
            f"  {COMMAND_LABELS[gesture_name]} -> "
            f"threshold={profile.thresholds[gesture_name]:.3f} "
            f"reposo={profile.rest_peaks[gesture_name]:.3f} "
            f"gesto={profile.gesture_peaks[gesture_name]:.3f}"
        )
    return profile


def load_calibration(calibration_path: Path) -> CalibrationProfile:
    return CalibrationProfile.from_dict(json.loads(calibration_path.read_text(encoding="utf-8")))


def detect_gesture(
    features: dict[str, float],
    calibration: CalibrationProfile,
    *,
    min_activation_ratio: float = 1.0,
    decision_margin: float = 0.08,
) -> tuple[str | None, dict[str, float], dict[str, float]]:
    normalized = {
        key: features[key] / max(calibration.thresholds[key], 1e-6)
        for key in DISPLAY_ORDER
    }
    raw_activation = {
        key: max(features[key] - calibration.rest_profile.get(key, 0.0), 0.0)
        for key in DISPLAY_ORDER
    }
    activation_total = sum(raw_activation.values())
    if activation_total <= 1e-6:
        return None, normalized, {key: 0.0 for key in DISPLAY_ORDER}

    current_shape = {
        key: raw_activation[key] / activation_total
        for key in DISPLAY_ORDER
    }

    class_scores: dict[str, float] = {}
    for gesture_name in DISPLAY_ORDER:
        template_profile = calibration.class_profiles.get(gesture_name, {})
        template_activation = {
            key: max(template_profile.get(key, 0.0) - calibration.rest_profile.get(key, 0.0), 0.0)
            for key in DISPLAY_ORDER
        }
        template_total = sum(template_activation.values())
        if template_total <= 1e-6:
            class_scores[gesture_name] = normalized[gesture_name]
            continue

        template_shape = {
            key: template_activation[key] / template_total
            for key in DISPLAY_ORDER
        }
        similarity = 1.0 - (
            sum(abs(current_shape[key] - template_shape[key]) for key in DISPLAY_ORDER) / 2.0
        )
        dominance = normalized[gesture_name]
        class_scores[gesture_name] = 0.65 * dominance + 0.35 * similarity

    ranked = sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
    gesture_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0

    if normalized[gesture_name] < min_activation_ratio:
        return None, normalized, class_scores
    if (best_score - second_score) < decision_margin:
        return None, normalized, class_scores
    return gesture_name, normalized, class_scores


def print_live_status(
    features: dict[str, float],
    normalized: dict[str, float],
    class_scores: dict[str, float],
) -> None:
    parts = []
    for key in DISPLAY_ORDER:
        parts.append(
            f"{COMMAND_LABELS[key]}={normalized[key]:.2f}x/{class_scores.get(key, 0.0):.2f}"
        )
    parts.append(f"fp1={features['front_left_span']:.2f}")
    parts.append(f"fp2={features['front_right_span']:.2f}")
    print("Estado:", " | ".join(parts))


def read_hotkey() -> str | None:
    if msvcrt is None or not msvcrt.kbhit():
        return None

    key = msvcrt.getwch()
    if key in ("\x00", "\xe0"):
        msvcrt.getwch()
        return None
    return key.lower()


def run_live_loop(
    detector: GestureDetector,
    calibration: CalibrationProfile,
    *,
    cooldown_seconds: float,
    status_every: float,
    min_activation_ratio: float,
    decision_margin: float,
    car_controller: CarController | None,
    recalibrate_callback: Callable[[], CalibrationProfile],
) -> None:
    print("")
    print("=== MODO VIVO ===")
    print("Ctrl+C o Q para salir.")
    print("R para reentrenar en caliente.")
    print("X o barra espaciadora para parar el carro manualmente.")
    print("+ para mas sensible, - para menos sensible.")
    if car_controller is None:
        print("Sin --car-port: solo se imprimen detecciones.")
    else:
        print("Cada deteccion manda un movimiento corto al carro y luego lo frena.")

    last_detection_at = 0.0
    last_status_at = 0.0

    while True:
        if car_controller is not None:
            car_controller.update()

        hotkey = read_hotkey()
        if hotkey == "q":
            break
        if hotkey == "r":
            print("")
            print("Reentrenando...")
            if car_controller is not None:
                car_controller.stop()
            calibration = recalibrate_callback()
            last_detection_at = time.monotonic()
            last_status_at = 0.0
            continue
        if hotkey in ("x", " "):
            if car_controller is not None:
                car_controller.stop()
                print(f"[{time.strftime('%H:%M:%S')}] CARRO -> parado ({CAR_STOP_COMMAND})")
            continue
        if hotkey in ("+", "="):
            min_activation_ratio = max(0.70, min_activation_ratio - 0.05)
            print(f"Sensibilidad aumentada. ratio minimo={min_activation_ratio:.2f}")
        if hotkey in ("-", "_"):
            min_activation_ratio = min(2.00, min_activation_ratio + 0.05)
            print(f"Sensibilidad reducida. ratio minimo={min_activation_ratio:.2f}")

        features = detector.read_features()
        if features is None:
            time.sleep(0.05)
            continue

        gesture_name, normalized, class_scores = detect_gesture(
            features,
            calibration,
            min_activation_ratio=min_activation_ratio,
            decision_margin=decision_margin,
        )
        now = time.monotonic()

        if gesture_name is not None and now - last_detection_at >= cooldown_seconds:
            if car_controller is not None:
                car_controller.trigger_movement(gesture_name)
            print(
                f"[{time.strftime('%H:%M:%S')}] DETECTADO -> "
                f"{COMMAND_LABELS[gesture_name]} "
                f"(ratio={normalized[gesture_name]:.2f}x, clase={class_scores[gesture_name]:.2f})"
            )
            last_detection_at = now
        elif status_every > 0 and now - last_status_at >= status_every:
            print_live_status(features, normalized, class_scores)
            last_status_at = now

        time.sleep(0.05)


def main() -> None:
    args = parse_args()
    if args.car_port and args.port and args.car_port.upper() == args.port.upper():
        raise SystemExit("El puerto del casco y el del carro no pueden ser el mismo.")

    board_id = BOARD_CHOICES[args.board]
    params = build_params(args)
    calibration_path = Path(args.calibration_file)
    car_controller: CarController | None = None

    BoardShim.enable_dev_board_logger()
    board = BoardShim(board_id, params)

    try:
        board.prepare_session()
        board.start_stream()
        time.sleep(max(args.window_seconds + 1.0, 2.0))

        detector = GestureDetector(
            board,
            board_id,
            front_left_channel=args.front_left_channel,
            front_right_channel=args.front_right_channel,
            line_noise_hz=args.line_noise,
            window_seconds=args.window_seconds,
        )

        print("Conexion establecida con la placa.")
        print(f"Board: {args.board}")
        print(f"Sampling rate: {detector.sampling_rate} Hz")
        print(f"Filas EEG BrainFlow: {detector.eeg_rows}")
        print(
            f"Canales frontales usados: {args.front_left_channel} y {args.front_right_channel} "
            f"(filas {detector.front_left_row} y {detector.front_right_row})"
        )
        if args.car_port:
            car_controller = CarController(
                port=args.car_port,
                baudrate=args.car_baudrate,
                movement_seconds=args.movement_seconds,
            )
            car_controller.connect()
        else:
            print("Sin puerto de carro: modo solo deteccion.")

        def do_recalibration() -> CalibrationProfile:
            return run_calibration(
                detector,
                board_name=args.board,
                front_left_channel=args.front_left_channel,
                front_right_channel=args.front_right_channel,
                calibration_path=calibration_path,
                threshold_scale=args.threshold_scale,
                training_seconds=args.training_seconds,
                training_rounds=args.training_rounds,
                break_seconds=args.break_seconds,
            )

        should_recalibrate = args.recalibrate or not calibration_path.exists()
        calibration = None

        if not should_recalibrate:
            calibration = load_calibration(calibration_path)
            if (
                calibration.board_name != args.board
                or calibration.front_left_channel != args.front_left_channel
                or calibration.front_right_channel != args.front_right_channel
                or not calibration.class_profiles
            ):
                print("La calibracion guardada no coincide con la configuracion actual. Se recalibrara.")
                should_recalibrate = True
            else:
                print(f"Usando calibracion existente: {calibration_path}")

        if should_recalibrate:
            calibration = do_recalibration()

        run_live_loop(
            detector,
            calibration,
            cooldown_seconds=args.cooldown_seconds,
            status_every=args.status_every,
            min_activation_ratio=args.min_activation_ratio,
            decision_margin=args.decision_margin,
            car_controller=car_controller,
            recalibrate_callback=do_recalibration,
        )
    except KeyboardInterrupt:
        print("")
        print("Interrumpido por el usuario.")
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    finally:
        if car_controller is not None:
            try:
                car_controller.close()
            except Exception:
                pass
        try:
            board.stop_stream()
        except Exception:
            pass
        try:
            board.release_session()
        except Exception:
            pass


if __name__ == "__main__":
    main()
