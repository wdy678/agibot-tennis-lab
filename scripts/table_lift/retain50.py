"""After qualification, smoothly add a fixed fraction of the existing closure span."""
import numpy as np

from preload_screen import Qualified
from servo import STEP, smooth

BASE_STROKE = .017
LEVELS = {"p17": 0., "r03": .003, "r06": .006, "r09": .009}
RAMP_SECONDS = .16


class Retain50(Qualified):
    """Same hand and body inputs as Qualified. No plant state or phase from the grader."""
    def __init__(self, *args, profile):
        super().__init__(*args, level=BASE_STROKE)
        self.increment = LEVELS[profile]

    def close(self, t, load):
        if self.arm == "B" and self.lift is not None and self.increment:
            elapsed = t - self.lift * STEP
            self.stroke = BASE_STROKE + self.increment * smooth(elapsed / RAMP_SECONDS)
        return super().close(t, load)


def controller(model, trajectory, job, observation):
    return Retain50(model, job["arm"], observation, trajectory, "ZL",
                    profile=job["profile"].split("-")[-1])
