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


def test_echo_filter_disabled_never_substitutes_median():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rover_tinyml.runtime_node import select_filtered_range
    hist = [3.0, 3.0, 0.30, 3.0, 3.0]          # a real near reading in the latest slot ... 
    near = [3.0, 3.0, 3.0, 3.0, 0.30]
    # model says "ghost" (p=0.1): disabled -> raw 0.30 is kept; enabled -> median 3.0 replaces it
    assert select_filtered_range(near, 0.1, 0.02, 3.5, 0.5, enabled=False) == 0.30
    assert select_filtered_range(near, 0.1, 0.02, 3.5, 0.5, enabled=True) == 3.0
    assert select_filtered_range(near, 0.9, 0.02, 3.5, 0.5, enabled=True) == 0.30
    assert select_filtered_range([3.0, float('inf')], 0.9, 0.02, 3.5, 0.5, enabled=False) == 3.5
    assert hist  # silence unused


def test_filtered_ranges_only_republished_after_new_raw_sample():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rover_tinyml.runtime_node import pop_fresh
    fresh = {}
    assert pop_fresh(fresh, 'front') is False          # nothing received yet
    fresh['front'] = True
    assert pop_fresh(fresh, 'front') is True           # first tick after a raw sample
    assert pop_fresh(fresh, 'front') is False          # stream stalled: no frozen value republished
    src = (PKG / 'runtime_node.py').read_text(encoding='utf-8')
    assert 'pop_fresh(self.range_fresh, sensor)' in src
