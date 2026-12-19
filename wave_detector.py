"""Detects side-to-side waving from the wrist's horizontal position (0..1)."""
from collections import deque


class WaveDetector:
    def __init__(self, window=1.1, min_amp=0.045, min_reversals=3, cooldown=2.2):
        self.window, self.min_amp = window, min_amp
        self.min_reversals, self.cooldown = min_reversals, cooldown
        self.samples = deque()
        self.last_wave_at = self.moving_until = float("-inf")

    def update(self, wrist_x, now):
        """Return True once when a wave is completed. None clears the history."""
        if wrist_x is None:
            self.samples.clear()
            self.moving_until = float("-inf")
            # Keep the last emitted wave's cooldown, but discard lost tracking.
            return False
        self.samples.append((now, wrist_x))
        while now - self.samples[0][0] > self.window:
            self.samples.popleft()
        if len(self.samples) < 5:
            return False
        xs = [x for _, x in self.samples]
        if max(xs) - min(xs) < self.min_amp:
            return False
        self.moving_until = now + 0.25

        reversals, last_direction, anchor = 0, 0, xs[0]
        for x in xs[1:]:
            if abs(x - anchor) >= 0.018:  # ignore jitter
                direction = 1 if x > anchor else -1
                if last_direction and direction != last_direction:
                    reversals += 1
                last_direction, anchor = direction, x

        if reversals >= self.min_reversals and now - self.last_wave_at >= self.cooldown:
            self.last_wave_at = now
            self.samples.clear()
            return True
        return False

    def is_moving(self, now):
        return now < self.moving_until
