_fantastic4_: A new, easy-to-sample, four-parameter limb darkening law
======================================================================

[![License: GPL-3](https://img.shields.io/github/license/emprice/fantastic-four?style=for-the-badge)](https://opensource.org/licenses/gpl-3.0)
[![GitHub stars](https://img.shields.io/github/stars/emprice/fantastic-four?style=for-the-badge)](https://github.com/emprice/fantastic-four/stargazers)

![fantastic4 light logo](/static/f4logo-light.svg#gh-light-mode-only)![fantastic4 dark logo](/static/f4logo-dark.svg#gh-dark-mode-only)

 + [Quickstart](#stopwatch-quickstart)
 + [Contributing](#octocat-contributing)

:stopwatch: Quickstart
----------------------

```python
import numpy as np
from fantastic4 import fantastic4

f4 = fantastic4(mode='x')
xs = f4.rvs(size=10_000)                    # draw some random parameters

mu = np.linspace(0, 1, 1_000)
I_mu = f4.intensity(mu, xs[0])              # evaluate a profile

_, x1, x2, x3 = xs.T
u1, u2, u3 = f4.map_xs_to_us(x1, x2, x3)    # convert between known parameterizations...
a1, a2, a3 = f4.get_as(xs)                  # ...or use the mode specified above as default
```

:octocat: Contributing
----------------------

If you find an issue with _fantastic4_, please open an issue or pull request on
GitHub. If you use _fantastic4_ in your work, please [cite the paper](/CITATION.cff).
