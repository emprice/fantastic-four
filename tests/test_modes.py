import unittest
import numpy as np
import scipy.stats as stats
from scipy.interpolate import PchipInterpolator
from fantastic4 import fantastic4
import matplotlib.pyplot as plt

class TestModeBase(unittest.TestCase):
    def setUp(self):
        raise unittest.SkipTest

    def test_intensity_lower_bound(self):
        greater_or_equal_zero = np.all(self.I >= 0, axis=0)
        self.assertTrue(np.all(greater_or_equal_zero))

    def test_intensity_upper_bound(self):
        less_or_equal_one = np.all(self.I <= 1, axis=0)
        self.assertTrue(np.all(less_or_equal_one))

    def test_intensity_monotonicity(self):
        monotonic = np.all(np.diff(self.I, axis=0) > 0, axis=0)
        self.assertTrue(np.all(monotonic))

class TestModeA(TestModeBase):
    def setUp(self, size=1_000, samp=1_000):
        self.f4 = fantastic4(mode='a')

        rng = np.random.default_rng(314159)
        f0 = stats.uniform.rvs(size=size, random_state=rng)
        u1 = stats.uniform.rvs(size=size, random_state=rng)
        u2 = stats.uniform.rvs(size=size, random_state=rng)
        u3 = stats.uniform.rvs(size=size, random_state=rng)

        x1, x2, x3 = self.f4.map_us_to_xs(u1, u2, u3)
        a1, a2, a3 = self.f4.map_xs_to_as(x1, x2, x3)

        self.a = np.stack((f0, a1, a2, a3), axis=-1)
        mu = np.linspace(0, 1, samp)
        self.I = self.f4.intensity(np.expand_dims(mu, 1), np.expand_dims(self.a, 0))

    def test_get_as(self):
        a_out = self.f4.get_as(self.a)
        self.assertTrue(np.allclose(self.a, a_out))

class TestModeX(TestModeBase):
    def setUp(self, size=1_000, samp=1_000):
        self.f4 = fantastic4(mode='x')

        rng = np.random.default_rng(314159)
        f0 = stats.uniform.rvs(size=size, random_state=rng)
        u1 = stats.uniform.rvs(size=size, random_state=rng)
        u2 = stats.uniform.rvs(size=size, random_state=rng)
        u3 = stats.uniform.rvs(size=size, random_state=rng)

        x1, x2, x3 = self.f4.map_us_to_xs(u1, u2, u3)

        self.x = np.stack((f0, x1, x2, x3), axis=-1)
        mu = np.linspace(0, 1, samp)
        self.I = self.f4.intensity(np.expand_dims(mu, 1), np.expand_dims(self.x, 0))

    def test_get_us(self):
        x_out = self.f4.get_xs(self.x)
        self.assertTrue(np.allclose(self.x, x_out))

class TestModeU(TestModeBase):
    def setUp(self, size=1_000, samp=1_000):
        self.f4 = fantastic4(mode='u')

        rng = np.random.default_rng(314159)
        f0 = stats.uniform.rvs(size=size, random_state=rng)
        u1 = stats.uniform.rvs(size=size, random_state=rng)
        u2 = stats.uniform.rvs(size=size, random_state=rng)
        u3 = stats.uniform.rvs(size=size, random_state=rng)

        self.u = np.stack((f0, u1, u2, u3), axis=-1)
        mu = np.linspace(0, 1, samp)
        self.I = self.f4.intensity(np.expand_dims(mu, 1), np.expand_dims(self.u, 0))

    def test_get_us(self):
        u_out = self.f4.get_us(self.u)
        self.assertTrue(np.allclose(self.u, u_out))

if __name__ == '__main__':
    unittest.main()
