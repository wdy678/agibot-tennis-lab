"""A bounded addition to the normal closure stroke. No plant identifiers."""
from slew50 import Slew50


class Contact50(Slew50):
    PROFILES = {"fine": (.012,.12), "mid": (.024,.18), "firm": (.035,.22)}

    def __init__(self, *args, profile):
        super().__init__(*args)
        self.increment, self.ceiling = self.PROFILES[profile]
        self.extra = 0.
        self.locked = False

    def close(self, t, load):
        u = super().close(t, load)
        if self.arm == "A" or t < 2.78:
            return u
        if min(load) >= .04 or self.lift is not None:
            self.locked = True
        if not self.locked:
            self.extra = min(self.ceiling, self.extra + self.increment)
        return u + self.span*self.extra
