---
name: symbolica
description: Use when writing or reviewing Python code that constructs, rewrites, displays, or numerically evaluates Symbolica expressions.
---

# Writing Python with Symbolica

## Build expressions directly

Call special functions on their argument. For example, write `(n - d/2).gamma()`.
Parsing a dummy `gamma(x)` and substituting the argument adds a parse and a tree
traversal to a single function call.

```python
from symbolica import N, S, Symbol

n, d, x, f = S("n", "d", "x", "f")
arg = n - d/2
amplitude = arg.gamma() * Symbol.PI**(d/2)
theta = x.asin()
root = (1 + x**2).sqrt()
term = f(2, x, Symbol.I)  # f is a user-defined function symbol
```

- Look on `Expression` for methods such as `.sin()`, `.exp()`, `.log()` and
  `.gamma()`. Look on `Symbol` for constants such as `Symbol.PI` and `Symbol.I`,
  and for callable built-in symbols. For example, `list(map(Symbol.GAMMA, [x, x + 1]))`
  applies gamma to both arguments.
- Symbols returned by `S` are callable. Write `f(x + 1)` to construct a call.
  Python operators and symbol calls accept numerical arguments directly, including
  `int`, `float`, `complex` and `Decimal`. Use Python's `**` for powers.
- Keep exact inputs exact. In `d/2`, Symbolica performs the division. For a
  standalone rational use `N(1)/3`. Python evaluates `1/3` to a float before
  Symbolica sees it in `N(1/3)` or `f(1/3)`.
- Use `E(text)` when the input is mathematical text. Parsing takes a global
  lock. Parse a fixed formula once and create reusable symbols and patterns
  outside hot loops. Inside the loop, operate on the expressions directly.

## Substitute, match, and transform

Use an ordinary symbol to replace a specific variable. A trailing underscore in
a symbol's **declared name** makes it a wildcard in a pattern.

```python
eps, a_ = S("eps", "a_")
expr = f(x) + eps
shifted = expr.replace(eps, N(1)/10**30)  # exact, even for a tiny value
rewritten = expr.replace(f(a_), a_**2)    # x**2 + eps
```

Use the returned expression. Choose the operation that gives the form you
need, e.g. `.expand()` for a sum of terms, `.collect(x)` to group powers of
`x`, or `.together().cancel()` to combine rational terms and cancel common
factors. For a local expansion, `x.exp().series(x, 0, 4)` returns a `Series`
through degree four, retaining the truncation order for further arithmetic.

## Evaluate at the required precision

Use expression keys in the substitution map. With a precision argument,
`evaluate` returns a Symbolica `ComplexFloat` at the requested working
precision in decimal digits. Omitting that argument gives a Python `complex`
at double precision. Start with integers, exact symbolic fractions, or
decimal inputs of sufficient precision. Increasing the working precision
cannot recover digits already rounded away in a Python float.

```python
value = (x/3).exp().evaluate({x: 1}, 60)
```

For many numerical points, build an evaluator once. The native batch interface
uses NumPy (available via `pip install 'symbolica[numpy]'`). Each input row
follows the parameter order given to `evaluator`. Each output row corresponds
to one point.

```python
poly = x**2 + n*x
ev = poly.evaluator([x, n])
values = ev.evaluate([[2., 3.], [4., 5.]])  # 10 and 36 in column 0
```

## Display and API lookup

Set display forms when declaring a symbol. In a Jupyter or marimo cell, end
with the expression itself so the frontend can use its rich representation.

```python
mu = S("mu", print={"latex": r"\mu", "mathml": "<mi>μ</mi>"})
mu * amplitude
```

For signatures and examples matching the installed version, open
`core.pyi` beside this file. Search for `class Expression:` for operations,
`class Symbol:` for built-ins, and `def S(` for symbol attributes and display
options. The upstream kernel calls its stub `symbolica.pyi`.

For a HEPkit calculation, the Community wheel includes
`examples/hep/hep_two_loop_kite.py`, which goes from a graph to exact and
numerical integration. Locate it relative to the distribution root with
`importlib.metadata.distribution("symbolica").locate_file("examples/hep/hep_two_loop_kite.py")`.
For general algebra examples, see the [Symbolica guide](https://symbolica.io/docs/).

## Run unlicensed computations serially

Without a license key, native Symbolica is free for non-commercial use with
one Symbolica thread in one process at a time per user on a machine.
Concurrent calls from different threads or processes can terminate the
process. Run Symbolica tests serially and reuse the active notebook kernel
when running examples. Eligible hobbyists can request a free key for parallel
use. [License options](https://symbolica.io/license/#get-hobbyist-license)
