"""STM32 telemetry is best-effort: every subscriber here must use qos_profile_sensor_data."""
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / 'rover_tinyml'


def test_stm32_telemetry_subscriptions_are_best_effort():
    checked = 0
    for f in PKG.glob('*.py'):
        for line in f.read_text(encoding='utf-8').splitlines():
            if 'create_subscription' not in line:
                continue
            if re.search(r'topics\["(imu_raw|wheel_ticks|pwm_feedback|range_front|range_left|range_right)"\]', line):
                checked += 1
                assert 'qos_profile_sensor_data' in line, f'{f.name}: {line.strip()}'
    assert checked >= 6
