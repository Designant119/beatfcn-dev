"""Rolling GPU-utilisation and data-wait gate shared by the local training driver.

Historically this lived inside the HN2 experiment runtime; the local driver only
needs the interval gate, so it lives here without any experiment-specific config.
"""
from collections import deque
from types import SimpleNamespace
import math

_DEFAULTS = dict(check_data_after_s=480., max_data_wait=.8, check_after_s=480., min_util=70.)


class ResourceGuard:
    """Last-eight interval means, original thresholds, missing samples stop."""
    def __init__(self, config=None):
        values = dict(_DEFAULTS)
        if config is not None:
            values.update({k: getattr(config, k) for k in _DEFAULTS if hasattr(config, k)})
        self.config = SimpleNamespace(**values)
        self.utilization = deque(maxlen=8)

    def observe(self, util, *, elapsed_s, data_wait_s, training_elapsed_s=None):
        if util is None or not math.isfinite(float(util)) or not 0 <= float(util) <= 100:
            raise RuntimeError('GPU utilization observation unavailable; fail closed')
        if not all(math.isfinite(v) and v >= 0 for v in (elapsed_s, data_wait_s)):
            raise RuntimeError('Invalid resource elapsed/wait meter')
        self.utilization.append(float(util))
        c = self.config
        if elapsed_s >= c.check_data_after_s and data_wait_s > c.max_data_wait * elapsed_s:
            raise RuntimeError(f'Data wait {data_wait_s:.3f}s of {elapsed_s:.3f}s exceeds80%')
        training_elapsed_s = elapsed_s if training_elapsed_s is None else training_elapsed_s
        mean = sum(self.utilization) / len(self.utilization)
        if training_elapsed_s >= c.check_after_s and mean < c.min_util:
            raise RuntimeError(f'GPU util {mean:.3f}% mean of {len(self.utilization)} intervals <70%')
        return dict(util_rolling_mean=mean, util_intervals=len(self.utilization))
