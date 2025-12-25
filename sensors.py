import numpy as np

class TemperatureSensor:
    def read(self, hour):
        base = 22 + 4 * np.sin((hour - 14) * np.pi / 12)
        return np.random.normal(base, 0.7)

class AmbientLightSensor:
    def read(self, hour):
        base = 1.0 if 7 <= hour <= 18 else 0.1
        return float(np.clip(np.random.normal(base, 0.05), 0, 1))

class MotionSensor:
    def read(self, hour):
        if 6 <= hour <= 9:
            p = 0.6
        elif 18 <= hour <= 23:
            p = 0.5
        elif 0 <= hour <= 5:
            p = 0.2
        else:
            p = 0.3
        return int(np.random.binomial(1, p))
