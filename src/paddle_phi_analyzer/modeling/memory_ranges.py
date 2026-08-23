"""Extract conservative byte and offset evidence from normalized calls."""

from __future__ import annotations

from dataclasses import dataclass

from .integer_ranges import IntegerRange, interval_for_operator, range_from


@dataclass(frozen=True)
class _ArgumentRange:
    status: str
    value: IntegerRange | None
    reason: str | None


_BYTE_ARGUMENTS: dict[str, tuple[int, ...]] = {
    'calloc': (0, 1),
    'cudaMalloc': (1,),
    'cudaMallocAsync': (1,),
    'cudaMemcpy': (2,),
    'cudaMemcpyAsync': (2,),
    'malloc': (0,),
    'memcpy': (2,),
    'memmove': (2,),
    'realloc': (1,),
}
_OFFSET_ARGUMENTS: dict[str, tuple[int, ...]] = {
    'offset': (0,),
    'offset_ptr': (0,),
}


def _argument_range(argument: object) -> _ArgumentRange:
    if not isinstance(argument, dict):
        return _ArgumentRange('unknown', None, 'bytes/offset 参数表达式无效。')
    safety = argument.get('integer_safety')
    if isinstance(safety, dict):
        status = safety.get('status')
        value = range_from(safety.get('mathematical_range'))
        if status == 'proved' and value is not None:
            if value.minimum < 0:
                return _ArgumentRange(
                    'unknown', value, 'bytes/offset 参数可能为负数。'
                )
            return _ArgumentRange('observed', value, None)
        return _ArgumentRange(
            'unknown',
            value,
            str(safety.get('reason') or 'bytes/offset 参数范围尚未证明。'),
        )
    value = range_from(argument.get('range'))
    if value is not None and value.minimum >= 0:
        return _ArgumentRange('observed', value, None)
    return _ArgumentRange('unknown', value, 'bytes/offset 参数范围尚未证明。')


def _combine(arguments: list[_ArgumentRange]) -> _ArgumentRange:
    if not arguments:
        return _ArgumentRange('unknown', None, 'bytes/offset 参数缺失。')
    if any(item.status != 'observed' for item in arguments):
        return _ArgumentRange(
            'unknown',
            None,
            next(
                (item.reason for item in arguments if item.reason is not None),
                'bytes/offset 参数范围尚未证明。',
            ),
        )
    result = arguments[0].value
    for item in arguments[1:]:
        if result is None or item.value is None:
            return _ArgumentRange(
                'unknown', None, 'bytes/offset 参数范围缺失。'
            )
        result = interval_for_operator('*', result, item.value)
    return _ArgumentRange('observed', result, None)


def _evidence(
    value: _ArgumentRange, *, indices: tuple[int, ...]
) -> dict[str, object]:
    return {
        'status': value.status,
        'argument_indices': list(indices),
        'range': value.value.to_dict() if value.value is not None else None,
        'reason': value.reason,
    }


def summarize_memory_call(call: dict[str, object]) -> dict[str, object] | None:
    """Summarize byte/offset arguments for one normalized memory call.

    The record is evidence about argument ranges only.  It intentionally does
    not claim allocation size, pointer provenance, lifetime, or access safety.
    """
    short_name = call.get('short_name')
    target = call.get('target')
    if not isinstance(short_name, str) or not isinstance(target, str):
        return None
    byte_indices = _BYTE_ARGUMENTS.get(short_name, ())
    offset_indices = _OFFSET_ARGUMENTS.get(short_name, ())
    if not byte_indices and not offset_indices:
        if 'offset' in short_name.lower():
            offset_indices = (0,)
        elif call.get('category') != 'memory':
            return None
    arguments = call.get('arguments')
    if not isinstance(arguments, list):
        arguments = []

    def selected(indices: tuple[int, ...]) -> _ArgumentRange:
        values = [
            _argument_range(arguments[index])
            if index < len(arguments)
            else _ArgumentRange('unknown', None, 'bytes/offset 参数缺失。')
            for index in indices
        ]
        return _combine(values)

    bytes_value = selected(byte_indices)
    offset_value = selected(offset_indices)
    return {
        'kind': 'memory-range',
        'target': target,
        'short_name': short_name,
        'bytes': _evidence(bytes_value, indices=byte_indices),
        'offset': _evidence(offset_value, indices=offset_indices),
        'capacity': {
            'status': 'unknown',
            'reason': 'allocation capacity、pointer provenance 和 lifetime 尚未绑定。',
        },
        'location': call.get('location'),
    }
