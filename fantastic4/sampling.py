import numpy as np
import scipy.stats as stats

class fantastic4:
    @staticmethod
    def pdf_x1(x1):
        return (2025 - x1**2) / 121500

    @staticmethod
    def pdf_x2_given_x1(x1, x2):
        return 15 * np.sqrt(15 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)) / \
            (49 * np.pi * (45 - x1) * (45 + x1))

    @staticmethod
    def pdf_x3_given_x1_and_x2(x1, x2, x3):
        return 189. / (2 * np.sqrt(5 * (39690 - 490 * x1**2 - 504 * x1 * x2 - 135 * x2**2)))

    def rvs(self, size=1, random_state=None):
        # draw two sets of standard uniform variates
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
            u2 = stats.uniform.rvs(size=size, random_state=random_state)
            bad_mask = (pdf_x2_given_x1(x1[inds], x2[inds]) < u2)
            if np.count_nonzero(bad_mask) == 0: break
            inds = inds[bad_mask]
            x2[inds] = stats.uniform.rvs(loc=x2min[inds], scale=x2max[inds]-x2min[inds],
                                         size=size, random_state=random_state)

        # draw x3 directly using its inverse cumulative distribution
        x3 = (-140 * x1 - 180 * x2 + (-1 + 2 * u3) * \
              np.sqrt(5 * (490 * (81 - x1**2) - 504 * x1 * x2 - 135 * x2**2))) / 189

        return np.column_stack((x1, x2, x3)).T

    def pdf(self, xs):
        x1, x2, x3 = xs
        return self.pdf_x1(x1) * self.pdf_x2_given_x1(x1, x2) * \
            self.pdf_x3_given_x1_and_x2(x1, x2, x3)

    def logpdf(self, xs):
        x1, x2, x3 = xs
        return np.log(self.pdf_x1(x1)) + np.log(self.pdf_x2_given_x1(x1, x2)) + \
            np.log(self.pdf_x3_given_x1_and_x2(x1, x2, x3))

# vim: set ft=python:
