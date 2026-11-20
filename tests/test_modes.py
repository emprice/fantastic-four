import unittest
import numpy as np
import scipy.stats as stats
from scipy.interpolate import PchipInterpolator
from fantastic4 import fantastic4
import matplotlib.pyplot as plt

class TestModeBase(unittest.TestCase):
    def setUp(self):
        '''Skip if not overridden (otherwise the base class will run as a
        test itself, which is not intended)'''
        raise unittest.SkipTest

    def test_intensity_lower_bound(self):
        '''Ensure all intensities are >= 0'''
        greater_or_equal_zero = np.all(self.I >= 0, axis=0)
        self.assertTrue(np.all(greater_or_equal_zero))

    def test_intensity_upper_bound(self):
        '''Ensure all intensities are <= 1'''
        less_or_equal_one = np.all(self.I <= 1, axis=0)
        self.assertTrue(np.all(less_or_equal_one))

    def test_intensity_monotonicity(self):
        '''Ensure intensities are monotonic in mu'''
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
        '''Getting `a_i` in mode `a` is the identity'''
        a_out = self.f4.get_as(self.a)
        self.assertTrue(np.allclose(self.a, a_out))

    def test_rvs(self, size=10_000):
        rng = np.random.default_rng(314159)
        f0, a1, a2, a3 = self.f4.rvs(size=size, random_state=rng).T

        self.assertTrue(np.all(f0 >= 0))
        self.assertTrue(np.all(f0 <= 1))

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
        '''Getting `x_i` in mode `x` is the identity'''
        x_out = self.f4.get_xs(self.x)
        self.assertTrue(np.allclose(self.x, x_out))

    def test_rvs(self, size=10_000):
        rng = np.random.default_rng(314159)
        f0, x1, x2, x3 = self.f4.rvs(size=size, random_state=rng).T

        self.assertTrue(np.all(f0 >= 0))
        self.assertTrue(np.all(f0 <= 1))

        x1min, x1max = self.f4._x1_bounds()
        self.assertTrue(np.all(x1 >= x1min))
        self.assertTrue(np.all(x1 <= x1max))

        x2min, x2max = self.f4._x2_bounds(x1)
        self.assertTrue(np.all(x2 >= x2min))
        self.assertTrue(np.all(x2 <= x2max))

        x3min, x3max = self.f4._x3_bounds(x1, x2)
        self.assertTrue(np.all(x3 >= x3min))
        self.assertTrue(np.all(x3 <= x3max))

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
        '''Getting `u_i` in mode `u` is the identity'''
        u_out = self.f4.get_us(self.u)
        self.assertTrue(np.allclose(self.u, u_out))

    def test_rvs(self, size=10_000):
        rng = np.random.default_rng(314159)
        u = self.f4.rvs(size=size, random_state=rng)

        self.assertTrue(np.all(u >= 0))
        self.assertTrue(np.all(u <= 1))

if __name__ == '__main__':
    unittest.main()
