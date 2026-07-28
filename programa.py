import argparse
import ctypes
import time

import serial
from serial import SerialException


VK_UP = 0x26
VK_DOWN = 0x28
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_ESC = 0x1B

DEFAULT_PORT = "COM6wsaddaadawssww"
DEFAULT_BAUDRATE = 9600
COMMAND_INTERVAL = 0.08

user32 = ctypes.windll.user32


def key_pressed(vk_code: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk_code) & 0x8000)


def get_command() -> tuple[str, str]:
    up = key_pressed(ord("W")) or key_pressed(VK_UP)
    down = key_pressed(ord("S")) or key_pressed(VK_DOWN)
    left = key_pressed(ord("A")) or key_pressed(VK_LEFT)
    right = key_pressed(ord("D")) or key_pressed(VK_RIGHT)

    if up and not down:
        return "F", "adelante"
    if down and not up:
        return "B", "atras"
    if left and not right:
        return "L", "izquierda"
    if right and not left:
        return "R", "derecha"

    return "X", "parado"


def send_command(arduino: serial.Serial, command: str) -> None:
    arduino.write(command.encode("ascii"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controla el ELEGOO Smart Robot Car V4 con el teclado."
    )
    parser.add_argument("--port", default=DEFAULT_PORT, help="Puerto serie, por ejemplo COM7")
    args = parser.parse_args()

    try:
        arduino = serial.Serial(args.port, DEFAULT_BAUDRATE, timeout=0.1)
    except SerialException as exc:
        print(f"No se pudo abrir {args.port}: {exc}")
        print("Cierra el Serial Monitor, otra terminal o una ejecucion vieja de programa.py.")
        return

    time.sleep(2.5)
    arduino.reset_input_buffer()
    send_command(arduino, "X")

    print(f"Conectado a {args.port} a {DEFAULT_BAUDRATE} baudios")
    print("Este programa requiere cargar primero el sketch de teclado en el Arduino.")
    print("Controles:")
    print("W o Flecha Arriba    -> adelante")
    print("S o Flecha Abajo     -> atras")
    print("A o Flecha Izquierda -> izquierda")
    print("D o Flecha Derecha   -> derecha")
    print("Q o ESC              -> salir")
    print("")
    print("Manten presionada una tecla para mover el carro.")

    last_command = ""
    last_label = ""
    last_sent_at = 0.0

    try:
        while True:
            if key_pressed(ord("Q")) or key_pressed(VK_ESC):
                break

            command, label = get_command()
            now = time.monotonic()

            if command != last_command or (now - last_sent_at) >= COMMAND_INTERVAL:
                send_command(arduino, command)
                last_command = command
                last_sent_at = now

            if label != last_label:
                print(f"Movimiento: {label}")
                last_label = label

            time.sleep(0.02)
    finally:
        try:
            send_command(arduino, "X")
            time.sleep(0.1)
        finally:
            arduino.close()
        print("Conexion cerrada.")


if __name__ == "__main__":
    main()
