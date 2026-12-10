#!/usr/bin/env python3
"""Safe hardware verification script for Thymio II on Windows 11.

Run this BEFORE autonomous maze navigation to validate:
  1. Serial port detection and USB connection via thymiodirect
  2. Live sensor readings (proximity, ground, buttons, motor speeds)
  3. Top RGB LED control
  4. Optional brief, low-speed motor pulse (only with --test-motors and confirmation)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running directly as `python scripts/test_thymio_hardware.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from thymio_maze.robot.thymio_driver import ThymioDriver, list_serial_ports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Safe Thymio II USB connection, sensor, LED, and motor test.'
    )
    parser.add_argument(
        '--port',
        type=str,
        default='',
        help='Explicit serial port (e.g. COM3). Leave empty for auto-detection.',
    )
    parser.add_argument(
        '--sensor-seconds',
        type=float,
        default=5.0,
        help='Duration in seconds to stream live sensor readings (default: 5.0).',
    )
    parser.add_argument(
        '--test-motors',
        action='store_true',
        help='Run a brief, low-speed motor pulse after explicit interactive confirmation.',
    )
    parser.add_argument(
        '--motor-speed',
        type=int,
        default=80,
        help='Low target speed for the motor pulse test (default: 80, max safe test: 150).',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print('=== Thymio II Hardware Diagnostic ===')
    ports = list_serial_ports()
    print(f'Detected serial ports: {ports if ports else "none"}')

    port = args.port or None
    driver = ThymioDriver(serial_port=port, auto_connect=False)

    try:
        print('Step 1/4: Connecting to Thymio II via thymiodirect...')
        driver.connect()
        print(f'Connected! Port: {driver.resolved_port}, Node ID: {driver.thymio_id}')

        print('Step 2/4: Waiting for first sensor packet...')
        deadline = time.monotonic() + 5.0
        while not driver.have_sensor_data() and time.monotonic() < deadline:
            time.sleep(0.05)

        if not driver.have_sensor_data():
            print('WARNING: Connected, but no sensor callback received within 5s.')
        else:
            print(
                f'Streaming sensors for {args.sensor_seconds:.1f}s '
                '(wave hand in front of IR sensors to verify):'
            )
            end_t = time.monotonic() + args.sensor_seconds
            while time.monotonic() < end_t:
                snap = driver.get_sensor_snapshot()
                print(
                    f'  prox={snap.proximity} | ground={snap.ground} | '
                    f'buttons={snap.buttons} | motor_speed={snap.motor_speed}'
                )
                time.sleep(0.25)

        print('Step 3/4: Testing top RGB LED (Blue -> Green -> Red -> Off)...')
        for name, rgb in (
            ('Blue', (0, 0, 32)),
            ('Green', (0, 32, 0)),
            ('Red', (32, 0, 0)),
            ('Off', (0, 0, 0)),
        ):
            print(f'  LED -> {name}')
            driver.set_led(*rgb)
            time.sleep(0.5)

        if args.test_motors:
            safe_speed = max(30, min(150, abs(int(args.motor_speed))))
            print('\nStep 4/4: SAFE MOTOR TEST')
            print('Ensure the Thymio II wheels are LIFTED OFF THE DESK or on a clear floor!')
            answer = input(
                f'Type YES to run a 0.6s forward pulse + 0.6s gentle turn at target {safe_speed}: '
            ).strip()
            if answer == 'YES':
                print('  Forward pulse (0.6s)...')
                driver.set_motor_targets(safe_speed, safe_speed)
                time.sleep(0.6)
                driver.stop_robot()
                time.sleep(0.4)

                print('  Gentle left spin (0.6s)...')
                driver.set_motor_targets(-safe_speed, safe_speed)
                time.sleep(0.6)
                driver.stop_robot()
                print('  Motor test complete. Motors stopped.')
            else:
                print('  Motor test skipped by user.')
        else:
            print('Step 4/4: Motor test skipped (pass --test-motors when ready).')

        print('\nHardware diagnostic finished safely.')
    except KeyboardInterrupt:
        print('\nInterrupted by user — stopping robot.')
    finally:
        driver.disconnect()


if __name__ == '__main__':
    main()
