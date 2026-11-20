import unittest
import numpy as np
import scipy.stats as stats
from fantastic4 import fantastic4

class TestMaps(unittest.TestCase):
    def setUp(self):
        self.f4 = fantastic4()

    def test_map_x_to_a(self, size=10_000):
        '''Test the mapping from `x_i` to `a_i`'''
        rng = np.random.default_rng(314159)
        u1 = stats.uniform.rvs(size=size, random_state=rng)
        u2 = stats.uniform.rvs(size=size, random_state=rng)
        u3 = stats.uniform.rvs(size=size, random_state=rng)

        x1, x2, x3 = self.f4.map_us_to_xs(u1, u2, u3)
        a1, a2, a3 = self.f4.map_xs_to_as(x1, x2, x3)
        y1, y2, y3 = self.f4.map_as_to_xs(a1, a2, a3)

        x = np.stack((x1, x2, x3), axis=-1)
        y = np.stack((y1, y2, y3), axis=-1)

        # There is a sign ambiguity with a_i, so we consider both possibilities
        c1 = np.isclose(x, +y)
        c2 = np.isclose(x, -y)
        self.assertTrue(np.all(np.all(c1, axis=-1) | np.all(c2, axis=-1)))

    def test_map_u_to_x(self, size=10_000):
        '''Test the mapping from `u_i` to `x_i`'''
        rng = np.random.default_rng(314159)
        u1 = stats.uniform.rvs(size=size, random_state=rng)
        u2 = stats.uniform.rvs(size=size, random_state=rng)
        u3 = stats.uniform.rvs(size=size, random_state=rng)

        x1, x2, x3 = self.f4.map_us_to_xs(u1, u2, u3)
        v1, v2, v3 = self.f4.map_xs_to_us(x1, x2, x3)

        u = np.stack((u1, u2, u3), axis=-1)
        v = np.stack((v1, v2, v3), axis=-1)

        self.assertTrue(np.allclose(u, v))

if __name__ == '__main__':
    unittest.main()
