# ELEGOO Smart Car - Dual Control (Keyboard & Brain-Computer Interface)

A real-time robotics and cybernetics control application designed for the **ELEGOO Smart Robot Car V4** (Arduino-based). This project features a dual-input control paradigm:

1. **Manual Mode (`programa.py`):** Low-latency keyboard telemetry control (using `W`, `A`, `S`, `D` or arrow keys) utilizing Windows OS user32 ctypes key hooks.
2. **BCI Mode (`detector_ultracortex.py`):** Brain-Computer Interface telemetry. It acquires raw EEG and EMG signals from an OpenBCI board (Cyton, Ganglion, or Daisy) via the `BrainFlow` API. Real-time Digital Signal Processing (DSP) separates and classifies facial gestures (symmetric eye blinks, asymmetric winks, and high-frequency jaw clenches) to drive the robotic car.

---

## 🏗️ System Architecture

The following diagram illustrates how inputs are processed and sent to the physical robotic car:

```mermaid
flowchart TD
    subgraph Inputs
        EEG[OpenBCI Cyton/Ganglion Headband] -->|Real-Time EEG/EMG Streams| BF[BrainFlow API]
        KB[Keyboard Inputs W,A,S,D / Arrows] -->|Ctypes User32 Hooks| MB[Manual Control: programa.py]
    end

    subgraph BCI Signal Processing [detector_ultracortex.py]
        BF -->|Mean Subtraction| DT[Detrending]
        DT -->|Notch Filter| NF[Remove 50/60Hz AC Line Noise]
        NF -->|4th-Order Zero-Phase Butterworth| BP[Bandpass Filter Split]
        
        BP -->|0.5 - 12.0 Hz| EOG[Low-Frequency EOG Channel]
        BP -->|20.0 - 45.0 Hz| EMG[High-Frequency EMG Channel]
        
        EOG -->|Symmetric Spikes| FWD[Blink -> FORWARD 'F']
        EOG -->|Left Asymmetric Spike| LFT[Left Wink -> LEFT 'L']
        EOG -->|Right Asymmetric Spike| RGT[Right Wink -> RIGHT 'R']
        EMG -->|Root Mean Square RMS| BWD[Jaw Clench -> BACKWARD 'B']
    end

    subgraph Hardware Output
        FWD & LFT & RGT & BWD -->|Serial ASCII Commands| COM[COM Serial Port / pyserial]
        MB -->|Serial ASCII Commands| COM
        COM -->|Baudrate 9600| ARD[Arduino Serial Controller]
        ARD -->|Motor Driver Shield| CAR[Physical Robotic Car]
    end

    classDef hardware fill:#1f2937,stroke:#4f46e5,stroke-width:2px,color:#fff;
    classDef process fill:#111827,stroke:#10b981,stroke-width:2px,color:#fff;
    class EEG,COM,ARD,CAR hardware;
    class BF,KB,MB,DT,NF,BP,EOG,EMG,FWD,LFT,RGT,BWD process;
```

---

## 🔬 Scientific & DSP Framework

Real-time biosignal interpretation requires isolating biological artifacts from noise.

### 1. Pre-Processing & Filtering
The EEG channels correspond to the frontal lobes (typically channels F3 and F4 on the Ultracortex headset):
- **Detrending:** The mean value is subtracted from the window to de-bias the signals:
  $$x_{\text{detrend}}[t] = x[t] - \frac{1}{W} \sum_{\tau=0}^{W-1} x[t-\tau]$$
- **Environmental Noise Removal:** Notch filters eliminate AC power line interference (50 Hz or 60 Hz).
- **Butterworth Bandpass Filter:** A zero-phase 4th-order Butterworth filter separates EOG (electrooculography) and EMG (electromyography) artifacts:
  - **EOG Bandpass (0.5–12.0 Hz):** Captures slow eye movements, blinks, and winks.
  - **EMG Bandpass (20.0–45.0 Hz):** Captures high-frequency muscle activation from jaw clenching.

### 2. Feature Extraction & Classification Formulas
Let $S_{\text{left}}$ and $S_{\text{right}}$ represent the robust amplitude span of the left and right EOG channels over a rolling window.

#### Asymmetry Metric
To identify winks (which occur on only one side), we compute a normalized asymmetry index:
$$\text{asymmetry} = \frac{|S_{\text{left}} - S_{\text{right}}|}{\max(S_{\text{left}}, S_{\text{right}}, \epsilon)}$$

#### Symmetric Blink (FORWARD 'F')
Blinks trigger symmetric amplitude spikes across both channels:
$$\text{blink\_score} = \min(S_{\text{left}}, S_{\text{right}}) \times \max(0, 1 - \text{asymmetry})$$

#### Asymmetric Winks (LEFT 'L' / RIGHT 'R')
Winks generate localized EOG activity on a single frontal channel:
$$\text{left\_wink\_score} = \max(S_{\text{left}} - S_{\text{right}}, 0)$$
$$\text{right\_wink\_score} = \max(S_{\text{right}} - S_{\text{left}}, 0)$$

#### Jaw Clench (BACKWARD 'B')
Jaw clenches stimulate the temporalis muscle, raising high-frequency EMG power:
$$\text{jaw\_score} = \text{median}\left(\sqrt{\frac{1}{W}\sum_{t=0}^{W-1} (EMG_c[t])^2}\right)$$

These scores are continuously matched against thresholds calibrated during a rest phase.

---

## ⚙️ Calibration JSON Configuration

Threshold profiles and resting metrics are saved to `ultracortex_calibration.json`:
- `rest_peaks`: Maximum signal scores captured when the user is at rest.
- `thresholds`: Dynamically calculated trigger bounds (e.g., $rest\_peak \times scaling\_factor$) for each command.
- `class_profiles`: Amplitude profiles mapping specific gestures.

---

## 🚀 Setup & Execution Guide

### Prerequisites
- Python 3.9+
- OpenBCI Cyton, Ganglion, or Daisy board (or use `synthetic` mode for software simulation)
- Arduino IDE (to upload the sketch to the ELEGOO V4 car)
- Hardware: USB Serial Dongle (for Arduino car connection), OpenBCI Bluetooth Dongle or WiFi Shield (for headset).

### 1. Installation
Install the required signal-processing and serial libraries:
```bash
pip install numpy brainflow pyserial
```

### 2. Arduino Setup
Upload your ELEGOO serial sketch to the robotic car. The sketch should read ASCII characters from Serial (`9600` baud) and execute commands:
- `F` ➡️ Move Forward
- `B` ➡️ Move Backward
- `L` ➡️ Spin Left
- `R` ➡️ Spin Right
- `X` ➡️ Stop Motors

### 3. Execution

#### Mode A: Keyboard Telemetry Control (Manual)
Run the keyboard controller script:
```bash
python programa.py --port COM6
```
*(Replace `COM6` with the COM port of your USB Bluetooth Serial adapter).*
- Hold **W, A, S, D** or **Arrow Keys** to steer the robot. Release keys to stop it (`X`).

#### Mode B: Brain-Computer Interface Control
Run the real-time EEG processor:
```bash
python detector_ultracortex.py --board cyton --port COM3 --car-port COM6
```
- `--board`: Board type (`cyton`, `ganglion`, `daisy`, or `synthetic` to test without hardware).
- `--port`: The connection port of the OpenBCI headset (e.g., `COM3`).
- `--car-port`: The connection port of the ELEGOO robotic car (e.g., `COM6`).

*Upon startup, follow the terminal instructions to perform a **10-second rest calibration** to configure your EEG/EMG threshold profile.*

---

## 📁 Repository Structure
```
├── detector_ultracortex.py        # BrainFlow EEG/EMG processor & BCI loop
├── programa.py                    # Windows ctypes Keyboard-Serial controller
├── ultracortex_calibration.json   # JSON file storing calibration profiles
├── .gitignore                     # Git exclusions
└── README.md                      # This file
```

---

## 👥 Authors
- **Xavier Peña** (Lead Neuro-engineer & Robotics Developer)
- **Joseph Salamea** (Collaborator)
