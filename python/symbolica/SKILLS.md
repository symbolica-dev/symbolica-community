---
name: symbolica
description: Use when writing or reviewing Python code that constructs, rewrites, displays, or numerically evaluates Symbolica expressions.
---

# Writing Python with Symbolica

Keep a Symbolica calculation in Symbolica from input to result. For example,
pattern rewrites belong on `Expression`, truncated expansions on `Series`,
and polynomial algorithms on `Polynomial`. If a familiar SymPy method name
is missing, look up the operation on the corresponding Symbolica type in
`core.pyi` beside this guide. A round trip through SymPy can lose symbol
namespaces, function attributes, and precision. Use SymPy only when the user
requests it. If an operation is unsupported in the installed version, report
the specific limitation.

## Build expressions directly

Call special functions on their argument. For example, write `(n - d/2).gamma()`.
Parsing a dummy `gamma(x)` and substituting the argument adds a parse and a tree
traversal to a single function call.

```python
from symbolica import Expression, N, S, Symbol

n, d, x, f = S("n", "d", "x", "f")
arg = n - d/2
amplitude = arg.gamma() * Symbol.PI**(d/2)
term = f(2, x, Symbol.I)  # f is a user-defined function symbol

def angular_factor(z: Expression) -> Expression:
    return z.asin() / (1 - z**2).sqrt()

form_factor = amplitude * angular_factor(x)
```

- When the argument is an expression, call its method directly, including
  in helper functions. A compound expression such as `1 - z**2` already has
  the `.sqrt()` method. Other methods include `.sin()`, `.exp()` and `.log()`.
- Use `Symbol` for constants such as `Symbol.PI` and `Symbol.I`, or when
  the function itself is needed as a value, e.g. `map(Symbol.GAMMA, args)`.
  A callable built-in can also accept Python numbers in a mixed-input API.
- Symbols returned by `S` are callable. Write `f(x + 1)` to construct a call.
  Python operators and symbol calls accept numerical arguments directly, including
  `int`, `float`, `complex` and `Decimal`. Use Python's `**` for powers.
- Keep exact inputs exact. In `d/2`, Symbolica performs the division. For a
  standalone rational use `N(1)/3`. Python evaluates `1/3` to a float before
  Symbolica sees it in `N(1/3)` or `f(1/3)`. If a helper accepts either an
  integer or an expression for `d`, multiplying by a precomputed `N(1)/2`
  keeps the integer case exact too.
- Use `E(text)` when the input is mathematical text. Parsing takes a global
  lock. Parse a fixed formula once and create reusable symbols and patterns
  outside hot loops. Inside the loop, operate on the expressions directly.

## Declare mathematical properties once

Give a symbol its attributes when you first create it. Symbolica uses them
while constructing expressions, including calls made elsewhere with the same
symbol. A symmetric bilinear form can then distribute and reorder its arguments.

```python
p, q = S("p", "q")
dot = S("kinematics::dot", is_symmetric=True, is_linear=True)
assert dot(p + q, p) == dot(p, p) + dot(p, q)
```

A namespace such as `kinematics::` keeps library symbols distinct. If two
symbols print alike but a substitution misses, inspect
`expr.format(show_namespaces=True)`. For assumptions such as `is_real=True`,
check `x.is_real() is True` when a proof is required. An unknown property
returns `None`. [Symbols and attributes](https://symbolica.io/docs/symbols/)

## Inspect and compare expressions

Symbolica normalizes after each operation, so `x + x == 2*x`. Python `==`
checks equality of the stored forms. For a polynomial identity, compare the
expanded difference to zero, e.g. `((x + 1)**2 - (x**2 + 2*x + 1)).expand() == 0`.
[Expression normalization](https://symbolica.io/docs/expressions/)

Inspect the expression directly. For a function call, `get_head()` gives its
function symbol and indexing gives its arguments. For example,
`x.gamma().get_head() == Symbol.GAMMA` and `f(n, d)[1] == d`. To process
additive terms, use `expr.terms()`. A product such as `n*d` is one term,
whereas iterating over the product visits its factors.

## Substitute, match, and transform

Assign the result of `replace` to keep the rewritten expression. Use an
ordinary symbol to replace a specific variable. A trailing underscore in
a symbol's **declared name** makes it a wildcard in a pattern. Inside a
function's argument list, `a_` captures one argument, `args__` captures one
or more, and `args___` also allows an empty sequence. Reusing a wildcard in a
pattern requires the same value at each occurrence.

```python
eps, a_ = S("eps", "a_")
expr = f(x) + eps
shifted = expr.replace(eps, N(1)/10**30)  # exact, even for a tiny value
rewritten = expr.replace(f(a_), a_**2)    # x**2 + eps
```

Use `replace_multiple` when renaming symbols simultaneously. Chaining two
replacements would let the second one act on the first one's output.
For a guarded rule, pass a deferred condition such as `a_.eq(n)` to
`replace`. Python would evaluate `a_ == n` before matching starts.
[Pattern matching](https://symbolica.io/docs/pattern_matching/)

```python
from symbolica import Replacement

swapped = f(n, d).replace_multiple([Replacement(n, d), Replacement(d, n)])
assert swapped == f(d, n)
```

For an ordered function with a variable number of arguments, capture the
prefix and suffix separately. Repeating the same single-argument wildcard
tests equality even when the argument is a compound expression. Give wildcards
in library rules a private namespace. Reusing a name such as `letter_` can
silently inherit an earlier declaration's `is_integer=True` and narrow the
matches. Build the rules once for a given head and reuse them. Here each
successful step deletes two letters or one empty word, so repetition terminates.

```python
word = S("word")
left, letter, right = S("words::left___", "words::letter_", "words::right___")
rules = [
    Replacement(word(left, letter, letter, right), word(left, right)),
    Replacement(word(), 1),
]
assert f(word(n, x, x, n)).replace_multiple(rules, repeat=True) == f(1)
```

For a rule that matches both a call and its child, use `nested=True` when
the outer rule needs the rewritten child. For example, removing a wrapper
from `f(f(x))` with `.replace(f(a_), a_, nested=True)` gives `x` in one
pass. For a Python replacement callback that only handles numeric literals,
use `a_.req_type(AtomType.Num)` as a guard to skip symbolic matches.

To transform a captured expression, defer the operation until the wildcard
has its value. Here the derivative acts on the argument captured by `a_`.
The same transformer can be reused across matches. [Transformers](https://symbolica.io/docs/transformers/)

```python
from symbolica import T

differentiate = T().derivative(x)
slope = f(x**3).replace(f(a_), a_.hold(differentiate))
assert slope == 3*x**2
```

## Extract coefficients and choose a polynomial domain

Choose the operation that gives the form you need, e.g. `.expand()` for a sum of terms, `.collect(x)` to group powers of
`x`, or `.together().cancel()` to combine rational terms and cancel common
factors. For a local expansion, `x.exp().series(x, 0, 4)` returns a `Series`
through degree four. Read a series coefficient by **exponent**. For example,
`x.exp().series(x, 0, 4)[3]` gives `N(1)/6`. An absent term within the
known range gives zero. An index at or beyond the remainder order raises
`IndexError`. [Series expansions](https://symbolica.io/docs/series/)

For the coefficient of a literal monomial, pass the monomial itself to
`coefficient`. Expand in the variable of interest first if the terms are
hidden inside products or powers. To extract all powers in one go,
`coefficient_list(x)` returns (power of `x`, coefficient) pairs.

```python
cubic = (1 + n*x)**3
assert cubic.expand(x).coefficient(x**2) == 3*n**2
```

For polynomial algorithms such as GCD or factorization, convert once with
`expr.to_polynomial(vars=[x, n])` to choose the variable order. Ordinary
conversion treats non-polynomial pieces as independent indeterminates. For
example, `(x + N(2).sqrt()).to_polynomial(extensions=[])` discovers the
algebraic coefficient and leaves only `x` as a variable. Convert back with
`.to_expression()`. [Polynomial domains](https://symbolica.io/docs/polynomials/)

For elimination, give every input polynomial the same variable order with
the variables to eliminate first. Request lexicographic order explicitly.
The basis elements independent of those variables generate the elimination
ideal. This example eliminates `t` from a parametrized parabola.

```python
from symbolica import Polynomial

t, y = S("t", "y")
order = [t, x, y]
system = [eq.to_polynomial(vars=order) for eq in (x - t, y - t**2)]
basis = Polynomial.groebner_basis(system, grevlex=False)
relations = [p.to_expression() for p in basis if not p.contains(t)]
assert len(relations) == 1
assert relations[0].replace(y, x**2).expand() == 0
```

For ideal membership, reduce the candidate polynomial against the basis
using the same monomial order and test for a zero remainder. [Polynomial API](https://symbolica.io/docs/python_api/Polynomial/)

## Solve equations and keep the branches

Pass an expression equal to zero, or build an equation with `.eq(rhs)`.
Choose a domain when it matters. The default is complex. For isolated
solutions, access each assignment by its symbol.

```python
from symbolica import Reals

branches = Expression.solve((x**2).eq(9), [x], domain=Reals)
assert {branch[x] for branch in branches} == {-3, 3}
```

For a family of solutions, inspect `branch.free_variables()`. For problems
with symbolic parameters, check `branch.conditions()` and the solution set's
`coverage` and `coverage_guard` before using a result at exceptional parameter
values. [Solving equations](https://symbolica.io/docs/solving/)

When a linear system already has a coefficient matrix and the caller only
needs one exact solution, use `Matrix.solve_any`. It handles consistent
underdetermined systems and raises `ValueError` for an inconsistent system.

```python
from symbolica import Matrix

A = Matrix.from_nested([[1, 2], [2, 4]])
b = Matrix.vec([3, 6])
solution = A.solve_any(b)
assert A * solution == b
```

## Evaluate at the required precision

Use expression keys in the substitution map. With a precision argument,
`evaluate` returns a Symbolica `ComplexFloat` at the requested working
precision in decimal digits. Omitting that argument gives a Python `complex`
at double precision. Start with integers, exact symbolic fractions, or
decimal inputs of sufficient precision. Increasing the working precision
cannot recover digits already rounded away in a Python float. For a rational
input in the numerical map, `Float.from_ratio(1, 3, decimal_digits=60)`
constructs one third directly at the chosen precision. For exact symbolic
substitution use `expr.replace(x, N(1)/3)` before evaluating.
[High-precision numbers](https://symbolica.io/docs/python_api/Float/#from_ratio)

```python
value = (x/3).exp().evaluate({x: 1}, 60)
real, imag = value.to_decimal_tuple(digits=50)  # round each component for output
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

For a vector of outputs and its Jacobian, differentiate once, then pass
all outputs and derivatives to `Expression.evaluator_multiple`. Symbolica
can share intermediate results across columns. For example, the three
columns below are a value and its two partial derivatives in parameter order.

```python
params = [x, n]
columns = [poly] + [poly.derivative(p) for p in params]
joint = Expression.evaluator_multiple(columns, params)
assert joint.evaluate([[2., 3.]]).tolist() == [[10., 7., 2.]]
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
For general algebra examples, see the [first steps guide](https://symbolica.io/docs/quick_start/).

## Run unlicensed computations serially

Without a license key, native Symbolica is free for non-commercial use with
one Symbolica thread in one process at a time per user on a machine.
Concurrent calls from different threads or processes can terminate the
process. In restricted mode, run tests serially and reuse the active notebook
kernel. If scheduling depends on license status, check `symbolica.is_licensed()`
in the active process. Licensed installations can use parallel workers. Leave
evaluator optimization at its default unless the workload needs a specific
worker count. Eligible hobbyists can request a free key for parallel use. [License options](https://symbolica.io/license/#get-hobbyist-license)
