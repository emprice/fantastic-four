import numpy as np

__version__ = "1.0.0"

def prototype(mu, a0, a1, a2, a3):
    return 2 * a0**2 * mu**0.5 + 8 * a0 * a1 * mu**0.75 / 3 + \
        (a1**2 + 2 * a0 * a2) * mu + 8 * a2 * a3 * mu**1.75 / 7 + \
        a3**2 * mu**2 / 2 + 8 * (a1 * a2 + a0 * a3) * mu**1.25 / 5 + \
        2 * (a2**2 + 2 * a1 * a3) * mu**1.5 / 3

def intensity(mu, fmin, x1, x2, x3):
    d = -210. / (140 * x1 + 105 * x2 + 84 * x3 + \
        np.sqrt(-245 * (-90 + 10 * x1**2 + 24 * x1 * x2 + 15 * x2**2) + \
                -840 * (7 * x1 + 9 * x2) * x3 - 3969 * x3**2))
    return fmin + (1 - fmin) * prototype(mu, 1. / d, x1, x2, x3)

def map_u_to_x(u1, u2, u3):
    x1min, x1max = -45, 45
    x1 = x1min + (x1max - x1min) * u1

    x2min = -28 * x1 / 15 - 7 * np.sqrt(2 * (2025 - x1**2) / 3) / 15
    x2max = -28 * x1 / 15 + 7 * np.sqrt(2 * (2025 - x1**2) / 3) / 15
    x2 = x2min + (x2max - x2min) * u2

    x3min = -20 * (7 * x1 + 9 * x2) / 189 - \
        np.sqrt(5 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)) / 189
    x3max = -20 * (7 * x1 + 9 * x2) / 189 + \
        np.sqrt(5 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)) / 189
    x3 = x3min + (x3max - x3min) * u3

    return x1, x2, x3
