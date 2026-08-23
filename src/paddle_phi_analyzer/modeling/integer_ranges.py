"""Shared integer domains and conservative interval arithmetic."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntegerRange:
    """A closed mathematical interval."""

    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        if self.minimum > self.maximum:
            raise ValueError('integer range minimum exceeds maximum')

    def to_dict(self) -> dict[str, int]:
        return {'min': self.minimum, 'max': self.maximum}


@dataclass(frozen=True)
class IntegerDomain:
    """The representable mathematical values for one machine integer type."""

    bits: int
    signed: bool

    def __post_init__(self) -> None:
        if self.bits <= 0:
            raise ValueError('integer domain requires positive bit width')

    @property
    def range(self) -> IntegerRange:
        if self.signed:
            return IntegerRange(
                -(1 << (self.bits - 1)),
                (1 << (self.bits - 1)) - 1,
            )
        return IntegerRange(0, (1 << self.bits) - 1)


_TYPE_DOMAINS = {
    'bool': IntegerDomain(1, False),
    'char': IntegerDomain(8, True),
    'signed char': IntegerDomain(8, True),
    'unsigned char': IntegerDomain(8, False),
    'short': IntegerDomain(16, True),
    'unsigned short': IntegerDomain(16, False),
    'int': IntegerDomain(32, True),
    'signed int': IntegerDomain(32, True),
    'unsigned': IntegerDomain(32, False),
    'unsigned int': IntegerDomain(32, False),
    'long': IntegerDomain(64, True),
    'long int': IntegerDomain(64, True),
    'unsigned long': IntegerDomain(64, False),
    'unsigned long int': IntegerDomain(64, False),
    'long long': IntegerDomain(64, True),
    'long long int': IntegerDomain(64, True),
    'unsigned long long': IntegerDomain(64, False),
    'unsigned long long int': IntegerDomain(64, False),
    'int8_t': IntegerDomain(8, True),
    'uint8_t': IntegerDomain(8, False),
    'int16_t': IntegerDomain(16, True),
    'uint16_t': IntegerDomain(16, False),
    'int32_t': IntegerDomain(32, True),
    'uint32_t': IntegerDomain(32, False),
    'int64_t': IntegerDomain(64, True),
    'uint64_t': IntegerDomain(64, False),
    'size_t': IntegerDomain(64, False),
    'std::size_t': IntegerDomain(64, False),
    'ptrdiff_t': IntegerDomain(64, True),
    'std::ptrdiff_t': IntegerDomain(64, True),
    'size_type': IntegerDomain(64, False),
    'std::streamsize': IntegerDomain(64, True),
    'streamsize': IntegerDomain(64, True),
    'int8': IntegerDomain(8, True),
    'uint8': IntegerDomain(8, False),
    'int16': IntegerDomain(16, True),
    'uint16': IntegerDomain(16, False),
    'int32': IntegerDomain(32, True),
    'uint32': IntegerDomain(32, False),
    'int64': IntegerDomain(64, True),
    'uint64': IntegerDomain(64, False),
}


def _normalize(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return ' '.join(
        value.replace('const ', '')
        .replace('volatile ', '')
        .replace('&', ' ')
        .replace('*', ' ')
        .split()
    )


def domain_for_type(value: object) -> IntegerDomain | None:
    """Return a known integer domain for an IR type or type spelling."""
    if isinstance(value, IntegerDomain):
        return value
    bits = getattr(value, 'bits', None)
    signed = getattr(value, 'signed', None)
    if isinstance(bits, int) and isinstance(signed, bool):
        try:
            return IntegerDomain(bits, signed)
        except ValueError:
            return None
    normalized = _normalize(value)
    return _TYPE_DOMAINS.get(normalized) if normalized else None


def range_from(value: object) -> IntegerRange | None:
    """Read a closed range from a JSON expression summary."""
    if isinstance(value, IntegerRange):
        return value
    if not isinstance(value, dict):
        return None
    minimum = value.get('min')
    maximum = value.get('max')
    if not isinstance(minimum, int) or not isinstance(maximum, int):
        return None
    try:
        return IntegerRange(minimum, maximum)
    except ValueError:
        return None


def interval_for_operator(
    operator: str, left: IntegerRange, right: IntegerRange
) -> IntegerRange | None:
    """Compute a conservative interval without applying machine wrapping."""
    if operator == '+':
        return IntegerRange(
            left.minimum + right.minimum,
            left.maximum + right.maximum,
        )
    if operator == '-':
        return IntegerRange(
            left.minimum - right.maximum,
            left.maximum - right.minimum,
        )
    if operator == '*':
        values = (
            left.minimum * right.minimum,
            left.minimum * right.maximum,
            left.maximum * right.minimum,
            left.maximum * right.maximum,
        )
        return IntegerRange(min(values), max(values))
    if operator == '/':
        if right.minimum <= 0 <= right.maximum:
            return None
        values = [
            _trunc_dividend(numerator, denominator)
            for numerator in (left.minimum, left.maximum)
            for denominator in (right.minimum, right.maximum)
        ]
        return IntegerRange(min(values), max(values))
    if operator == '%':
        if right.minimum <= 0 <= right.maximum:
            return None
        limit = max(abs(right.minimum), abs(right.maximum)) - 1
        minimum = 0 if left.minimum >= 0 else -limit
        maximum = 0 if left.maximum <= 0 else limit
        return IntegerRange(minimum, maximum)
    return None


def _trunc_dividend(numerator: int, denominator: int) -> int:
    quotient = abs(numerator) // abs(denominator)
    return -quotient if (numerator < 0) != (denominator < 0) else quotient


def interval_fits(
    value: IntegerRange | None, domain: IntegerDomain | None
) -> bool:
    if value is None or domain is None:
        return False
    target = domain.range
    return value.minimum >= target.minimum and value.maximum <= target.maximum


def domain_record(domain: IntegerDomain | None) -> dict[str, object] | None:
    if domain is None:
        return None
    return {
        'bits': domain.bits,
        'signed': domain.signed,
        'range': domain.range.to_dict(),
    }


def range_record(value: IntegerRange | None) -> dict[str, int] | None:
    return value.to_dict() if value is not None else None


def is_arithmetic_operator(operator: object) -> bool:
    return isinstance(operator, str) and operator in {'+', '-', '*', '/', '%'}
