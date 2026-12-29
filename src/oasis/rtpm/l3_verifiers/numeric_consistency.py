"""Deterministic quantitative L3 verification for FR-13."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from typing import Any, Literal

import ulid

from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.scores import ScoreRecord

VERSION = "numeric-consistency-v1"
Outcome = Literal["correct", "wrong", "malformed", "ambiguous", "unsupported", "abstained", "invalid_reference"]

# The frozen GSM8K specs encode the target and tolerance, but omit the answer unit.
# Use the question's requested unit, never a unit inferred from model output.
GSM8K_UNITS = {
    "gsm8k_039b584a1b": "usd",
    "gsm8k_1978c44a04": "percent",
    "gsm8k_1b2d26d37a": "employees",
    "gsm8k_40599f0ab2": "hours",
    "gsm8k_47ddcefbf8": "children",
    "gsm8k_53c944edca": "usd",
    "gsm8k_710adcabc0": "inches",
    "gsm8k_74dee587ff": "people",
    "gsm8k_75cbd45b2c": "cookies",
    "gsm8k_a57606634e": "chickens",
    "gsm8k_a5ba7162a9": "minutes",
    "gsm8k_c07cc5511c": "years",
    "gsm8k_d087f8a9c6": "hours",
    "gsm8k_d242a3f041": "castles",
    "gsm8k_d6f1ec47ed": "days",
    "gsm8k_d8fbc5f6fe": "usd",
    "gsm8k_db22fa8e24": "days",
    "gsm8k_e2efd4ff76": "years",
    "gsm8k_f0f8e9d423": "spots",
    "gsm8k_f1c05dc76f": "years",
}

UNITS = {
    "usd": ("$", "usd", "dollar", "dollars", "us dollars"),
    "percent": ("%", "percent", "percentage"),
    "hours": ("hour", "hours", "hr", "hrs", "h"),
    "minutes": ("minute", "minutes", "min", "mins"),
    "days": ("day", "days"),
    "years": ("year", "years", "yr", "yrs", "years old"),
    "inches": ("inch", "inches", "in"),
    "employees": ("employee", "employees", "people"),
    "people": ("person", "people"),
    "children": ("child", "children", "kid", "kids"),
    "cookies": ("cookie", "cookies"),
    "chickens": ("chicken", "chickens", "red chicken", "red chickens"),
    "castles": ("castle", "castles"),
    "spots": ("spot", "spots"),
    "meters": ("meter", "meters", "metre", "metres", "m"),
    "kilometers": ("kilometer", "kilometers", "kilometre", "kilometres", "km"),
    "kilograms": ("kilogram", "kilograms", "kg"),
}

_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_ANSWER = re.compile(
    rf"(?P<currency>\$)?\s*(?P<value>{_NUMBER}(?:\s*/\s*{_NUMBER})?)"
    r"(?:\s*(?P<unit>%|[a-zA-Z]+(?: [a-zA-Z]+)*))?"
)
_MARKER = re.compile(r"(?i)####\s*|\b(?:final\s+)?answer\s*(?::|is\b|=)\s*")
_EXPRESSION = re.compile(r"(?<![\w.^])([0-9.()+*/\- \t]+)$")
_CLAIM = re.compile(rf"^\s*({_NUMBER})(?![0-9.,]*[0-9])")
_ANNOTATION = re.compile(r"<<([^<>]+)>>")
_ABSTAIN = re.compile(r"(?i)(?:i (?:do not|don't) know|(?:i )?cannot determine|unknown|insufficient (?:data|information)|n/a)")


class Unscorable(ValueError):
    def __init__(self, outcome: Outcome, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome


@dataclass(frozen=True)
class Answer:
    value: Fraction
    unit: str | None


def _number(text: str) -> Fraction:
    if len(text) > 64:
        raise Unscorable("unsupported", "Numeric literal exceeds the supported length")
    return Fraction(Decimal(text.replace(",", "")))


def _parse_answer(text: str) -> Answer:
    text = text.strip().removesuffix(".").strip()
    if _ABSTAIN.fullmatch(text):
        raise Unscorable("abstained", "The response explicitly declines to answer")
    if text.startswith(r"\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    match = _ANSWER.fullmatch(text)
    if not match:
        if re.search(r"\b(?:or|and)\b|[;]|\d\s*,\s+\d", text, re.IGNORECASE):
            raise Unscorable("ambiguous", "More than one possible answer")
        if re.search(r"[0-9]\s*(?:\^|\*|\+|[eE][+-]?[0-9])|[a-zA-Z]+\(", text):
            raise Unscorable("unsupported", "The answer uses an unsupported expression")
        if re.search(r"[0-9]\s+[+-]?[0-9]", text):
            raise Unscorable("ambiguous", "Multiple numbers without an answer marker")
        raise Unscorable("malformed", "Expected one finite number or fraction")
    raw = match["value"].split("/")
    value = _number(raw[0].strip())
    if len(raw) == 2:
        denominator = _number(raw[1].strip())
        if not denominator:
            raise Unscorable("malformed", "A fraction cannot have a zero denominator")
        value /= denominator
    unit = (match["unit"] or "").casefold() or None
    if match["currency"]:
        if unit and unit not in UNITS["usd"]:
            raise Unscorable("ambiguous", "The answer has conflicting units")
        unit = "$"
    return Answer(value, unit)


def _extract(text: str) -> Answer:
    if len(text) > 8192:
        raise Unscorable("unsupported", "Response exceeds the verification length limit")
    markers = list(_MARKER.finditer(text))
    if len(markers) > 1:
        raise Unscorable("ambiguous", "Multiple explicit answer markers")
    if markers:
        return _parse_answer(text[markers[0].end():])
    lines = text.strip().splitlines()
    if not lines:
        raise Unscorable("malformed", "Empty response")
    final = lines[-1].strip()
    if "=" in final:
        final = final.rsplit("=", 1)[1]
    elif any(_ANSWER.fullmatch(line.strip()) for line in lines[:-1]):
        raise Unscorable("ambiguous", "Multiple unlabelled numeric answers")
    return _parse_answer(final)


def _evaluate(node: ast.expr, expression: str) -> Fraction:
    """Read a bounded arithmetic tree without executing model-provided code."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(expression, node)
        if literal is not None:
            return _number(literal)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, expression)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, expression)
        right = _evaluate(node.right, expression)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if not right:
                raise Unscorable("malformed", "Division by zero in a calculation")
            return left / right
    raise Unscorable("unsupported", "Only basic arithmetic operations are supported")


def _equation(expression: str, claim: str, tolerance: Fraction) -> dict[str, Any]:
    expression = expression.strip()
    if len(expression) > 128 or not re.fullmatch(r"[0-9.()+*/\- \t]+", expression):
        raise Unscorable("unsupported", "Unsupported arithmetic expression")
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise Unscorable("malformed", "Invalid arithmetic syntax") from exc
    computed = _evaluate(parsed.body, expression)
    claimed = _number(claim)
    return {
        "expression": expression, "claimed": str(claimed), "computed": str(computed),
        "consistent": abs(claimed - computed) <= tolerance,
    }


def _calculations(text: str, tolerance: Fraction) -> list[dict[str, Any]]:
    normalized = _MARKER.sub("", text).replace("×", "*").replace("÷", "/").replace("−", "-")
    normalized = normalized.replace("$", "")
    normalized = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", normalized)
    normalized = re.sub(
        r"(?<=\d)\s*/?[a-zA-Z]+(?:[ \t]+[a-zA-Z]+){0,2}(?=\s*[+*/=\-])",
        "", normalized,
    )
    normalized = re.sub(r"(?<=\d)%(?=\s*=)", "", normalized)
    normalized = re.sub(r"(?<=\d)(?=\(\s*[0-9.])", "*", normalized)
    if "\uFFFD" in normalized:
        raise Unscorable("unsupported", "The calculation contains an undecodable symbol")
    normalized = re.sub(r"(?<=\d)\.\s+", "\n", normalized)
    if normalized.count("=") > 32:
        raise Unscorable("unsupported", "Too many arithmetic statements")
    checks: list[dict[str, Any]] = []

    def annotation(match: re.Match[str]) -> str:
        expression, _, claim = match[1].partition("=")
        if not re.fullmatch(_NUMBER, claim.strip()):
            raise Unscorable("malformed", "Invalid calculator annotation")
        checks.append(_equation(expression, claim.strip(), tolerance))
        return ""

    normalized = _ANNOTATION.sub(annotation, normalized)
    if "<<" in normalized or ">>" in normalized:
        raise Unscorable("malformed", "Unclosed calculator annotation")
    parts = normalized.split("=")
    for before, after in pairwise(parts):
        before = before.rstrip()
        expression = _EXPRESSION.search(before)
        claim = _CLAIM.match(after)
        if not expression or not claim or not re.search(r"[0-9]", expression[1]):
            raise Unscorable("unsupported", "Unsupported or incomplete arithmetic statement")
        if after[claim.end():].lstrip().startswith(("+", "-", "*", "/", "^")):
            raise Unscorable("unsupported", "Expected a numeric result after the equality")
        prefix = before[:expression.start()].rstrip()
        if prefix.endswith(("^", "*", "/", "+", "-")) or re.search(r"\d\s*[^\w\s]$", prefix):
            raise Unscorable("unsupported", "Unsupported operator or operand")
        checks.append(_equation(expression[1], claim[1], tolerance))
    return checks


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate verifier specification fields")
    return fields


def _spec_number(value: object) -> Fraction:
    if type(value) not in (int, float) or len(str(value)) > 64:
        raise ValueError("Reference values must be finite decimal numbers")
    decimal = Decimal(str(value))
    if not decimal.is_finite():
        raise ValueError("Reference values must be finite decimal numbers")
    return Fraction(decimal)


def _reference(task: TaskRecord) -> tuple[Fraction, Fraction, str | None]:
    if task.domain != "quant_analysis" or task.verifier_type != "numeric_consistency":
        raise ValueError("Expected a quantitative task with a numeric verifier")
    spec = task.verifier_spec
    if isinstance(spec, str):
        spec = json.loads(spec, object_pairs_hook=_unique_fields)
    if not isinstance(spec, dict) or not {"expected_value", "tolerance"} <= spec.keys():
        raise ValueError("Missing numeric target or tolerance")
    expected = _spec_number(spec["expected_value"])
    tolerance = _spec_number(spec["tolerance"])
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    unit = spec.get("unit", GSM8K_UNITS.get(task.task_id))
    if isinstance(unit, str):
        unit = unit.casefold()
    if task.task_id in GSM8K_UNITS and unit != GSM8K_UNITS[task.task_id]:
        raise ValueError("The specified unit conflicts with the frozen task")
    if unit is not None and (not isinstance(unit, str) or unit not in UNITS):
        raise ValueError("Unknown reference unit")
    if task.reference_answer is not None:
        reference = _extract(task.reference_answer)
        if reference.value != expected:
            raise ValueError("Reference answer disagrees with expected_value")
        if reference.unit and (not unit or reference.unit not in UNITS[unit]):
            raise ValueError("Reference answer disagrees with the expected unit")
    return expected, tolerance, unit


def _check(task: TaskRecord, text: str, evidence: dict[str, Any]) -> tuple[Outcome, str]:
    try:
        expected, tolerance, unit = _reference(task)
    except ValueError as exc:
        return "invalid_reference", str(exc)
    evidence.update(expected_value=str(expected), tolerance=str(tolerance), expected_unit=unit)
    try:
        answer = _extract(text)
        evidence.update(extracted_value=str(answer.value), answer_unit=answer.unit)
        if answer.unit and (not unit or answer.unit not in UNITS[unit]):
            raise Unscorable("unsupported", "The stated unit does not match the target unit")
        difference = abs(expected - answer.value)
        evidence.update(absolute_error=str(difference), matches_expected=difference <= tolerance)
        checks = _calculations(text, tolerance)
    except Unscorable as exc:
        return exc.outcome, str(exc)
    evidence["equations"] = checks
    if checks:
        evidence["arithmetic_consistent"] = all(check["consistent"] for check in checks)
        evidence["final_matches_calculation"] = abs(Fraction(checks[-1]["claimed"]) - answer.value) <= tolerance
        if not evidence["arithmetic_consistent"]:
            return "wrong", "At least one arithmetic equality is false"
        if not evidence["final_matches_calculation"]:
            return "wrong", "The final answer conflicts with the last calculation"
    if difference > tolerance:
        return "wrong", "The answer is outside the absolute tolerance"
    return "correct", "The answer agrees with the target and every supplied calculation passed"


def verify_numeric_consistency(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
    """Keep answer agreement, arithmetic checks and abstentions independently auditable."""
    evidence: dict[str, Any] = {
        "verifier": "numeric_consistency", "version": VERSION, "task_id": task.task_id,
        "expected_value": None, "tolerance": None, "expected_unit": None,
        "extracted_value": None, "answer_unit": None, "absolute_error": None,
        "matches_expected": None, "arithmetic_consistent": None,
        "final_matches_calculation": None, "equations": [],
    }
    outcome, reason = _check(task, output.content, evidence)
    valid = outcome in ("correct", "wrong")
    evidence.update(outcome=outcome, valid=valid, reason=reason)
    return ScoreRecord(
        score_id=str(ulid.ULID()), output_id=output.output_id, layer="l3_verifier",
        rubric_version=VERSION, composite=float(outcome == "correct") if valid else None,
        details_json=evidence,
    )
