import pandas as pd
from simulation.sensors import TemperatureSensor, AmbientLightSensor, MotionSensor

def rule_based_policy(hour, motion, ambient):
    if motion == 1 and (hour >= 18 or hour <= 6 or ambient < 0.3):
        return 1
    return 0

class SmartHomeController:
    def __init__(self):
        self.temp = TemperatureSensor()
        self.light = AmbientLightSensor()
        self.motion = MotionSensor()
        self.log = pd.DataFrame(columns=[
            "time", "hour", "temperature",
            "ambient_light", "motion", "light_on"
        ])

    def step(self, t):
        hour = t % 24
        record = {
            "time": t,
            "hour": hour,
            "temperature": self.temp.read(hour),
            "ambient_light": self.light.read(hour),
            "motion": self.motion.read(hour),
        }
        record["light_on"] = rule_based_policy(
            hour, record["motion"], record["ambient_light"]
        )
        self.log.loc[len(self.log)] = record

    def run(self, steps=720):
        for t in range(steps):
            self.step(t)
        self.log["light_on"] = self.log["light_on"].astype(int)
        self.log["motion"] = self.log["motion"].astype(int)
        self.log["hour"] = self.log["hour"].astype(int)
        return self.log.copy()
