"""Symbolica computer algebra for Python.

Expand the square of a sum.

```python
from symbolica import S

x = S("x")
print(((x + 1)**2).expand())  # 1+2*x+x^2
```

Coding agents should read `SKILLS.md` next to this file for API usage and examples.
"""

from symbolica.core import *
from symbolica import data

data.configure()
