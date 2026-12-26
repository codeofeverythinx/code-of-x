"""One clock for the picture and the sound of the V8.

theta(T) is the crank angle on screen, in degrees; the plugs fire at every
multiple of 90. In slow motion the sound uses the very same angle. At full
speed the ear hears the true engine speed, while the eye sees a slower
crank (at 8,000 rpm sixty pictures a second would show only a blur).
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

END = 35.5
SLOW, WIDE = 5.0, 14.0                  # cylinder 1 alone, then all eight again
IGNITE = 10.2                           # the one big bang
CUT = 31.0                              # ignition off
CLOSE = 34.45                           # the parts start to come back
RATE = 1000
GRID = np.arange(int(END * RATE) + 1) / RATE

# cylinder 1 in slow motion: seconds, degrees
KEYS = np.array([(5.0, 345), (6.2, 440), (7.4, 545), (8.4, 632), (9.2, 688), (9.75, 710),
                 (10.12, 716), (IGNITE, 720), (10.45, 744), (10.9, 790), (11.5, 835),
                 (12.3, 900), (13.2, 992), (14.0, 1080)])
FIRST, LAST = 345.0, 1080.0
SPEED_IN, SPEED_OUT = 13.2, 17.5        # rpm where slow motion begins and ends

RPM = [(0, 3000), (0.3, 5000), (0.85, 6600), (1.3, 4300), (1.8, 2600), (2.2, 1700),
       (2.7, 700), (3.3, 230), (4.0, 62), (5.0, SPEED_IN)]
RPM2 = [(14.0, SPEED_OUT), (22.0, 720), (22.7, 760), (23.1, 4300), (23.6, 1750), (24.1, 1500),
        (24.5, 6200), (25.1, 2300), (25.7, 1700), (27.4, 4300), (29.6, 8000), (31.0, 8000)]


def _track(keys, T):
    t, r = np.array(keys, float).T
    return np.exp(PchipInterpolator(t, np.log(r))(T))


def rpm(T):                             # what the ear hears
    T = np.asarray(T, float)
    r = np.where(T < SLOW, _track(RPM, np.clip(T, 0, SLOW)),
                 _track(RPM2, np.clip(T, WIDE, CUT)))
    bounce = 1 - 0.045 * (np.sin(2 * np.pi * 9 * (T - 29.7)) > 0.2) * (T > 29.7)
    r = r * np.where(T < CUT, bounce, np.exp(-(T - CUT) / 0.45))
    return np.where((T >= SLOW) & (T < WIDE), 0.0, r)


def _seen(fires):                       # fires per second on screen
    return np.where(fires < 8, fires, 8 + 23 * (1 - np.exp(-(np.maximum(fires, 8) - 8) / 170)))


def _angle(speed):                      # integrate outwards from the slow part
    step = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2)] / RATE * 90
    a = PchipInterpolator(*KEYS.T)(np.clip(GRID, SLOW, WIDE))
    i, j = int(SLOW * RATE), int(WIDE * RATE)
    return np.where(GRID < SLOW, step - step[i] + FIRST,
                    np.where(GRID > WIDE, step - step[j] + LAST, a))


_fires = rpm(GRID) / 15
SOUND = _angle(_fires)
_v = _seen(_fires)
# at the end the crank picks up speed again, to meet the first picture
_v = _v + _seen(np.full(1, 200.0)) * np.clip((GRID - CLOSE) / (END - CLOSE), 0, 1) ** 2
SEEN = _angle(_v)
_gap = (SEEN[0] - SEEN[-1]) % 720       # and arrives at the same angle
_x = np.clip((GRID - 31.6) / 3.2, 0, 1)
SEEN = SEEN + _gap * _x * _x * (3 - 2 * _x)


def theta(T):                           # crank angle on screen
    return np.interp(np.asarray(T, float) % END, GRID, SEEN)


def fires():                            # when each plug fires: seconds, number 0..7
    k = np.arange(np.ceil(SOUND[0] / 90), np.floor(SOUND[-1] / 90) + 1)
    t = np.interp(k * 90, SOUND, GRID)
    ok = t < CUT
    return t[ok], (k[ok] % 8).astype(int)
