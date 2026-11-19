import numpy as np
import scipy.stats as stats

__version__ = '1.0.0'

class fantastic4:
    '''Wrapper around all functionality for using the Fantastic4 stellar
    limb darkening parameterization.'''

    def __init__(self, mode='x'):
        '''Create an instance of the `fantastic4` class using the
        parameterization specified by `mode`. All inputs and outputs
        without a parameterization specified will use this by default.'''
        if mode not in ['a', 'x', 'u']:
            raise ValueError(f'Unknown mode \'{mode}\'')
        self.mode = mode

    @staticmethod
    def _aux(mu, a0, a1, a2, a3):
        '''Helper for evaluating the auxiliary function.'''
        return 2 * a0**2 * mu**0.5 + 8 * a0 * a1 * mu**0.75 / 3 + \
            (a1**2 + 2 * a0 * a2) * mu + 8 * a2 * a3 * mu**1.75 / 7 + \
            a3**2 * mu**2 / 2 + 8 * (a1 * a2 + a0 * a3) * mu**1.25 / 5 + \
            2 * (a2**2 + 2 * a1 * a3) * mu**1.5 / 3

    def intensity(self, mu, as_or_xs_or_us):
        '''Evaluate the limb darkening profile at the positions `mu`, using
        the default parameterization.'''
        if self.mode == 'a':
            f0, a1, a2, a3 = np.moveaxis(as_or_xs_or_us, -1, 0)
        elif self.mode == 'x':
            f0, x1, x2, x3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            a1, a2, a3 = self.map_xs_to_as(x1, x2, x3)
        elif self.mode == 'u':
            f0, u1, u2, u3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_us_to_xs(u1, u2, u3)
            a1, a2, a3 = self.map_xs_to_as(x1, x2, x3)
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

        return f0 + (1 - f0) * self._aux(mu, 1., a1, a2, a3) / self._aux(1., 1., a1, a2, a3)

    @staticmethod
    def _pdf_x1(x1):
        '''Helper for evaluating the marginalized pdf of `x1`.'''
        return (2025 - x1**2) / 121500

    @staticmethod
    def _pdf_x2_given_x1(x1, x2):
        '''Helper for evaluating the conditional pdf of `x2`.'''
        return 15 * np.sqrt(15 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)) / \
            (49 * np.pi * (45 - x1) * (45 + x1))

    @staticmethod
    def _pdf_x3_given_x1_and_x2(x1, x2, x3):
        '''Helper for evaluating the conditional pdf of `x3`.'''
        return 189. / (2 * np.sqrt(5 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)))

    @staticmethod
    def map_as_to_xs(a1, a2, a3):
        '''Convert the given `a_i` parameters to `x_i` parameters.'''
        d = np.sqrt(fantastic4._aux(1., 1., a1, a2, a3))
        return a1 / d, a2 / d, a3 / d

    @staticmethod
    def map_xs_to_as(x1, x2, x3):
        '''Convert the given `x_i` parameters to `a_i` parameters.'''
        d = -210. / (140 * x1 + 105 * x2 + 84 * x3 +
                np.sqrt(-245 * (-90 + 10 * x1**2 + 24 * x1 * x2 + 15 * x2**2) +
                    -840 * (7 * x1 + 9 * x2) * x3 - 3969 * x3**2))
        return x1 * d, x2 * d, x3 * d

    @staticmethod
    def _x1_bounds():
        '''Get the bounds of the `x_1` parameters.'''
        return -45, 45

    @staticmethod
    def _x2_bounds(x1):
        '''Get the bounds of the `x_2` parameters, given `x_1`.'''
        x2min = -28 * x1 / 15 - 7 * np.sqrt(2 * (2025 - x1**2) / 3) / 15
        x2max = -28 * x1 / 15 + 7 * np.sqrt(2 * (2025 - x1**2) / 3) / 15
        return x2min, x2max

    @staticmethod
    def _x3_bounds(x1, x2):
        '''Get the bounds of the `x_3` parameters, given `x_1` and `x2`.'''
        x3min = -20 * (7 * x1 + 9 * x2) / 189 - np.sqrt(5 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)) / 189
        x3max = -20 * (7 * x1 + 9 * x2) / 189 + np.sqrt(5 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)) / 189
        return x3min, x3max

    @staticmethod
    def map_xs_to_us(x1, x2, x3):
        '''Convert the given `x_i` parameters to `u_i` parameters.'''
        x1min, x1max = fantastic4._x1_bounds()
        x2min, x2max = fantastic4._x2_bounds(x1)
        x3min, x3max = fantastic4._x3_bounds(x1, x2)
        return (x1 - x1min) / (x1max - x1min), (x2 - x2min) / (x2max - x2min), (x3 - x3min) / (x3max - x3min)

    @staticmethod
    def map_us_to_xs(u1, u2, u3):
        '''Convert the given `u_i` parameters to `x_i` parameters.'''
        x1min, x1max = fantastic4._x1_bounds()
        x1 = x1min + u1 * (x1max - x1min)

        x2min, x2max = fantastic4._x2_bounds(x1)
        x2 = x2min + u2 * (x2max - x2min)

        x3min, x3max = fantastic4._x3_bounds(x1, x2)
        x3 = x3min + u3 * (x3max - x3min)

        return x1, x2, x3

    def get_us(self, as_or_xs_or_us):
        '''Using the default parameterization, convert the input to `u_i`.'''
        if self.mode == 'a':
            f0, a1, a2, a3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_as_to_xs(x1, x2, x3)
        elif self.mode == 'x':
            f0, x1, x2, x3 = np.moveaxis(as_or_xs_or_us, -1, 0)
        elif self.mode == 'u':
            return as_or_xs_or_us
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

        u1, u2, u3 = self.map_xs_to_us(x1, x2, x3)
        return np.stack((f0, u1, u2, u3), axis=-1)

    def get_xs(self, as_or_xs_or_us):
        '''Using the default parameterization, convert the input to `x_i`.'''
        if self.mode == 'a':
            f0, a1, a2, a3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_as_to_xs(a1, a2, a3)
        elif self.mode == 'x':
            return as_or_xs_or_us
        elif self.mode == 'u':
            f0, u1, u2, u3 = np.moveaxis(xs_or_us, -1, 0)
            x1, x2, x3 = self.map_us_to_xs(u1, u2, u3)
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

        return np.stack((f0, x1, x2, x3), axis=-1)

    def get_as(self, as_or_xs_or_us):
        '''Using the default parameterization, convert the input to `a_i`.'''
        if self.mode == 'a':
            return as_or_xs_or_us
        elif self.mode == 'x':
            f0, x1, x2, x3 = np.moveaxis(as_or_xs_or_us, -1, 0)
        elif self.mode == 'u':
            f0, u1, u2, u3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_us_to_xs(u1, u2, u3)
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

        d = -210. / (140 * x1 + 105 * x2 + 84 * x3 + \
                np.sqrt(-245 * (-90 + 10 * x1**2 + 24 * x1 * x2 + 15 * x2**2) +
                        -840 * (7 * x1 + 9 * x2) * x3 - 3969 * x3**2))
        return np.stack((f0, x1 * d, x2 * d, x3 * d), axis=-1)

    def rvs(self, size=1, random_state=None):
        '''Draw random samples of the parameters, returned in the default
        parameterization.'''
        # draw two sets of standard uniform variates
        f0 = stats.uniform.rvs(size=size, random_state=random_state)
        u1 = stats.uniform.rvs(size=size, random_state=random_state)
        u3 = stats.uniform.rvs(size=size, random_state=random_state)

        # draw x1 directly using its inverse cumulative distribution
        tmp = np.arctan2(2 * np.sqrt((1 - u1) * u1), -1 + 2 * u1) / 3
        x1 = 45 * (np.cos(tmp) - np.sqrt(3) * np.sin(tmp))

        # draw x2 using rejection sampling
        x2min = -28 * x1 / 15 - (7. / 15) * np.sqrt((2. / 3) * (2025 - x1**2))
        x2max = -28 * x1 / 15 + (7. / 15) * np.sqrt((2. / 3) * (2025 - x1**2))
        x2 = stats.uniform.rvs(loc=x2min, scale=x2max-x2min,
                               size=size, random_state=random_state)
        inds = np.arange(size, dtype=int)
        while True:
            u2 = stats.uniform.rvs(size=inds.size, random_state=random_state)
            bad_mask = (self._pdf_x2_given_x1(x1[inds], x2[inds]) < u2)
            if np.count_nonzero(bad_mask) == 0: break
            inds = inds[bad_mask]
            x2[inds] = stats.uniform.rvs(loc=x2min[inds], scale=x2max[inds]-x2min[inds],
                                         size=inds.size, random_state=random_state)

        # draw x3 directly using its inverse cumulative distribution
        x3 = (-140 * x1 - 180 * x2 + (-1 + 2 * u3) * \
              np.sqrt(5 * (490 * (81 - x1**2) - 504 * x1 * x2 - 135 * x2**2))) / 189

        if self.mode == 'a':
            a1, a2, a3 = self.map_xs_to_as(x1, x2, x3)
            return np.column_stack((f0, a1, a2, a3))
        elif self.mode == 'x':
            return np.column_stack((f0, x1, x2, x3))
        elif self.mode == 'u':
            u1, u2, u3 = self.map_xs_to_us(x1, x2, x3)
            return np.column_stack((f0, u1, u2, u3))
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

    def pdf(self, as_or_xs_or_us):
        '''Evaluate the pdf of the input parameters in the default
        parameterization.'''
        if self.mode == 'a':
            f0, a1, a2, a3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_as_to_xs(a1, a2, a3)
        elif self.mode == 'x':
            f0, x1, x2, x3 = np.moveaxis(as_or_xs_or_us, -1, 0)
        elif self.mode == 'u':
            f0, u1, u2, u3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_us_to_xs(u1, u2, u3)
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

        return self._pdf_x1(x1) * self._pdf_x2_given_x1(x1, x2) * \
            self._pdf_x3_given_x1_and_x2(x1, x2, x3)

    def logpdf(self, as_or_xs_or_us):
        '''Evaluate the logpdf of the input parameters in the default
        parameterization.'''
        if self.mode == 'a':
            f0, a1, a2, a3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_as_to_xs(a1, a2, a3)
        elif self.mode == 'x':
            f0, x1, x2, x3 = np.moveaxis(as_or_xs_or_us, -1, 0)
        elif self.mode == 'u':
            f0, u1, u2, u3 = np.moveaxis(as_or_xs_or_us, -1, 0)
            x1, x2, x3 = self.map_us_to_xs(u1, u2, u3)
        else:
            raise ValueError(f'Invalid mode \'{self.mode}\'')

        return np.log(self._pdf_x1(x1)) + np.log(self._pdf_x2_given_x1(x1, x2)) + \
            np.log(self._pdf_x3_given_x1_and_x2(x1, x2, x3))
