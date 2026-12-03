"""Deterministic calculation engine with dependency tracking.

SPECS.md §19 is blunt about the requirement: calculations are *not* done by the
neural model. This module is the deterministic engine, and it enforces three
properties that a language model cannot:

1. **No arbitrary code.** Expressions are parsed with :mod:`ast` and evaluated
   against a whitelist of node types and functions. ``__import__`` is not in the
   list, and neither is attribute access.
2. **Dependency tracking.** A derived value records the inputs it read. Correcting
   an input invalidates exactly the values that depended on it and recomputes them
   in dependency order; unrelated calculations are untouched.
3. **Authority rules.** A correction does not silently overwrite a value from a
   more authoritative source. Equal-authority conflicts raise unless the caller
   explicitly resolves them (SPECS.md §19.2).
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable

from .quantity import Money

MAX_EXPRESSION_LENGTH = 512
MAX_DEPTH = 24

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Constant,
    ast.Call,
    ast.keyword,
    ast.Name,
    ast.Load,
    ast.IfExp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)


class CalculationError(ValueError):
    """Raised for an invalid expression, unknown name or type error."""


class ExpressionNotAllowed(CalculationError):
    """Raised when an expression contains anything outside the whitelist."""


class CalculationConflict(CalculationError):
    """Raised when a correction contradicts an equal-or-higher authority value."""


_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_COMPARES: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
}


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a value came from: source id, version and authority."""

    source: str
    authority: int = 0
    version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "authority": self.authority, "version": self.version}


@dataclass(frozen=True, slots=True)
class CalculationTrace:
    name: str
    expression: str
    value: Any
    dependencies: tuple[str, ...]
    recomputed: bool
    provenance: Provenance | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "value": _serialise(self.value),
            "dependencies": list(self.dependencies),
            "recomputed": self.recomputed,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass
class _Derived:
    expression: str
    dependencies: tuple[str, ...]
    tree: ast.Expression
    value: Any = None
    computed: bool = False
    stale: bool = False
    recompute_count: int = 0


@dataclass
class CalculationEngine:
    """A small, auditable spreadsheet: named inputs and derived expressions."""

    inputs: dict[str, Any] = field(default_factory=dict)
    input_provenance: dict[str, Provenance] = field(default_factory=dict)
    derived: dict[str, _Derived] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    _sequence: int = 0

    # -- authoring -------------------------------------------------------
    def set(
        self,
        name: str,
        value: Any,
        *,
        source: str = "input",
        authority: int = 0,
        resolve_conflict: bool = False,
    ) -> None:
        """Set an input value, applying the authority rule from SPECS.md §19.2."""

        _check_name(name)
        if name in self.derived:
            raise CalculationError(f"{name!r} is derived and cannot be set directly")

        existing = self.inputs.get(name)
        existing_provenance = self.input_provenance.get(name)
        if existing is not None and existing_provenance is not None and existing != value:
            incoming = Provenance(source=source, authority=authority, version=self._sequence)
            if authority < existing_provenance.authority:
                raise CalculationConflict(
                    f"refusing to overwrite {name!r} from {existing_provenance.source!r} "
                    f"(authority {existing_provenance.authority}) with {source!r} "
                    f"(authority {authority})"
                )
            if authority == existing_provenance.authority and not resolve_conflict:
                raise CalculationConflict(
                    f"conflicting values for {name!r} at equal authority: "
                    f"{existing!r} ({existing_provenance.source}) vs {value!r} ({source}). "
                    "Pass resolve_conflict=True with an explicit precedence decision."
                )
            self._record(name, existing, value, existing_provenance, incoming)

        self.inputs[name] = value
        self.input_provenance[name] = Provenance(source=source, authority=authority, version=self._sequence)
        self._sequence += 1
        self._invalidate(name)

    def define(self, name: str, expression: str) -> None:
        _check_name(name)
        if name in self.inputs:
            raise CalculationError(f"{name!r} is an input and cannot be redefined as derived")
        tree = _parse(expression)
        dependencies = tuple(sorted(_referenced_names(tree) - set(self.derived) - set(_FUNCTIONS)))
        self.derived[name] = _Derived(expression=expression, dependencies=dependencies, tree=tree)
        for other in self.derived.values():
            other.dependencies = tuple(
                sorted(_referenced_names(other.tree) - set(_FUNCTIONS))
            )
        self._check_cycles()

    def definitions(self) -> dict[str, str]:
        """Derived names and their expressions, in authoring order.

        Order matters because a derived value may depend on an earlier one, and a
        restore that redefines them out of order would fail to resolve.
        """

        return {name: item.expression for name, item in self.derived.items()}

    # -- evaluation ------------------------------------------------------
    def value(self, name: str) -> Any:
        if name in self.inputs:
            return self.inputs[name]
        if name not in self.derived:
            raise CalculationError(f"unknown value {name!r}")
        return self._evaluate_derived(name).value

    def trace(self, name: str) -> CalculationTrace:
        if name in self.inputs:
            return CalculationTrace(
                name=name,
                expression="",
                value=self.inputs[name],
                dependencies=(),
                recomputed=False,
                provenance=self.input_provenance.get(name),
            )
        derived = self._evaluate_derived(name)
        return CalculationTrace(
            name=name,
            expression=derived.expression,
            value=derived.value,
            dependencies=derived.dependencies,
            recomputed=derived.recompute_count > 0,
        )

    def recalculate(self) -> tuple[str, ...]:
        """Recompute every stale derived value, in dependency order.

        Staleness is a state the caller can inspect; recomputation is separate so a
        batch of corrections can be applied before anything is recalculated
        (SPECS.md §19.2: invalidate dependents, then reevaluate).
        """

        recomputed: list[str] = []
        for name in self._topological_order():
            item = self.derived.get(name)
            if item is None or not item.stale:
                continue
            self._evaluate_derived(name)
            recomputed.append(name)
        return tuple(recomputed)

    def evaluate_all(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in self._topological_order():
            if name in self.derived:
                out[name] = self._evaluate_derived(name).value
            else:
                out[name] = self.inputs[name]
        return out

    def compare(self, left: str, right: str) -> str:
        """Threshold comparison used by numerical decision types (SPECS.md §12.3)."""

        left_value = self.value(left)
        right_value = self.value(right)
        outcome = "WITHIN_LIMIT" if left_value <= right_value else "EXCEEDS_LIMIT"
        return outcome

    # -- introspection ---------------------------------------------------
    def stale_names(self) -> tuple[str, ...]:
        return tuple(sorted(name for name, item in self.derived.items() if item.stale))

    def dependencies_of(self, name: str) -> tuple[str, ...]:
        return tuple(sorted(self._dependents(name)))

    def history_entries(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.history)

    # -- internals -------------------------------------------------------
    def _evaluate_derived(self, name: str) -> _Derived:
        item = self.derived[name]
        if item.computed and not item.stale:
            return item
        # resolve derived dependencies first: a formula may name another derived
        # value that has never been evaluated in this session
        for dependency in item.dependencies:
            if dependency in self.derived:
                self._evaluate_derived(dependency)
        try:
            item.value = _evaluate_node(item.tree.body, self._namespace())
        except ZeroDivisionError as exc:
            # A deterministic engine that leaks ZeroDivisionError hands the API an
            # uncontrolled exception, and the operator an internal error instead of
            # the name of the calculation that cannot be evaluated.
            raise CalculationError(
                f"cannot evaluate {name!r}: division by zero in {item.expression!r}"
            ) from exc
        item.computed = True
        item.stale = False
        item.recompute_count += 1
        return item

    def _namespace(self) -> dict[str, Any]:
        namespace: dict[str, Any] = dict(self.inputs)
        for name, item in self.derived.items():
            if item.computed and not item.stale:
                namespace[name] = item.value
        return namespace

    def _invalidate(self, changed: str) -> None:
        for name in self._dependents(changed):
            if name in self.derived:
                self.derived[name].stale = True
                self.derived[name].computed = False

    def _dependents(self, changed: str) -> set[str]:
        affected: set[str] = set()
        frontier = {changed}
        while frontier:
            current = frontier.pop()
            for name, item in self.derived.items():
                if current in item.dependencies and name not in affected:
                    affected.add(name)
                    frontier.add(name)
        return affected

    def _topological_order(self) -> list[str]:
        order: list[str] = []
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            item = self.derived.get(name)
            if item is not None:
                for dependency in item.dependencies:
                    if dependency in self.derived:
                        visit(dependency)
            order.append(name)

        for name in sorted({*self.inputs, *self.derived}):
            visit(name)
        return order

    def _check_cycles(self) -> None:
        for name in self.derived:
            seen: set[str] = set()
            stack = [name]
            while stack:
                current = stack.pop()
                if current in seen:
                    raise CalculationError(f"cyclic dependency involving {current!r}")
                seen.add(current)
                item = self.derived.get(current)
                if item is None:
                    continue
                stack.extend(dep for dep in item.dependencies if dep in self.derived)

    def _record(
        self,
        name: str,
        old: Any,
        new: Any,
        old_provenance: Provenance,
        new_provenance: Provenance,
    ) -> None:
        self.history.append(
            {
                "name": name,
                "previous": _serialise(old),
                "value": _serialise(new),
                "previous_source": old_provenance.source,
                "source": new_provenance.source,
                "authority": new_provenance.authority,
                "sequence": len(self.history),
            }
        )


def _evaluate_node(node: ast.AST, namespace: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, (int, float, str, bool)) or value is None:
            return value
        raise ExpressionNotAllowed(f"unsupported constant {value!r}")

    if isinstance(node, ast.Name):
        if node.id in namespace:
            return namespace[node.id]
        raise CalculationError(f"unknown name {node.id!r}")

    if isinstance(node, ast.BinOp):
        operation = _BINOPS.get(type(node.op))
        if operation is None:
            raise ExpressionNotAllowed(f"operator {type(node.op).__name__} is not allowed")
        return operation(_evaluate_node(node.left, namespace), _evaluate_node(node.right, namespace))

    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_node(node.operand, namespace)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.Not):
            return not operand
        raise ExpressionNotAllowed(f"operator {type(node.op).__name__} is not allowed")

    if isinstance(node, ast.BoolOp):
        values = [_evaluate_node(value, namespace) for value in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)

    if isinstance(node, ast.Compare):
        left = _evaluate_node(node.left, namespace)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            operation = _COMPARES.get(type(op))
            if operation is None:
                raise ExpressionNotAllowed(f"comparison {type(op).__name__} is not allowed")
            right = _evaluate_node(comparator, namespace)
            if not operation(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        return (
            _evaluate_node(node.body, namespace)
            if _evaluate_node(node.test, namespace)
            else _evaluate_node(node.orelse, namespace)
        )

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise ExpressionNotAllowed(
                "only approved functions are allowed: " + ", ".join(sorted(_FUNCTIONS))
            )
        if node.keywords:
            raise ExpressionNotAllowed("keyword arguments are not allowed in formulas")
        arguments = [_evaluate_node(argument, namespace) for argument in node.args]
        return _FUNCTIONS[node.func.id](*arguments)

    raise ExpressionNotAllowed(
        f"{type(node).__name__} is not allowed in a calculation; expressions are data, not code"
    )


def _parse(expression: str) -> ast.Expression:
    if not isinstance(expression, str) or not expression.strip():
        raise CalculationError("expression must be a non-empty string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(f"expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"invalid expression {expression!r}: {exc.msg}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ExpressionNotAllowed(
                f"{type(node).__name__} is not allowed in a calculation; expressions are data, "
                "not code"
            )
        if isinstance(node, ast.Constant) and isinstance(node.value, complex):
            raise ExpressionNotAllowed("complex numbers are not allowed")
        if isinstance(node, ast.Call):
            # checked at definition time so an invalid formula fails when it is
            # authored, not at 3am when it is first evaluated
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                raise ExpressionNotAllowed(
                    "only approved functions are allowed: " + ", ".join(sorted(_FUNCTIONS))
                )
            if node.keywords:
                raise ExpressionNotAllowed("keyword arguments are not allowed in formulas")
            if any(isinstance(argument, ast.Starred) for argument in node.args):
                raise ExpressionNotAllowed("starred arguments are not allowed in formulas")
    _check_depth(tree, 0)
    return tree


def _check_depth(node: ast.AST, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ExpressionNotAllowed(f"expression nests deeper than {MAX_DEPTH} levels")
    for child in ast.iter_child_nodes(node):
        _check_depth(child, depth + 1)


def _referenced_names(tree: ast.Expression) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not name.isidentifier():
        raise CalculationError(f"invalid value name {name!r}")


def _serialise(value: Any) -> Any:
    if isinstance(value, Money):
        return value.to_dict()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return str(value)


__all__ = [
    "CalculationConflict",
    "CalculationEngine",
    "CalculationError",
    "CalculationTrace",
    "ExpressionNotAllowed",
    "MAX_DEPTH",
    "MAX_EXPRESSION_LENGTH",
    "Provenance",
]
