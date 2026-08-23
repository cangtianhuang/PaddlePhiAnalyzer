"""Conservative launch geometry and built-in thread-index evidence."""

from __future__ import annotations

from .integer_ranges import IntegerRange, range_from

_BUILTIN_NAMES = {'threadIdx', 'blockIdx', 'blockDim', 'gridDim', 'warpSize'}


def _range(expression: object) -> IntegerRange | None:
    if not isinstance(expression, dict):
        return None
    safety = expression.get('integer_safety')
    if isinstance(safety, dict):
        value = range_from(safety.get('mathematical_range'))
        if safety.get('status') == 'proved' and value is not None:
            return value
    value = range_from(expression.get('range'))
    if value is not None:
        return value
    integer = expression.get('value')
    if expression.get('kind') == 'integer' and isinstance(integer, int):
        return IntegerRange(integer, integer)
    return None


def _dimension(expression: object) -> dict[str, object]:
    value = _range(expression)
    if value is None:
        return {
            'status': 'unknown',
            'range': None,
            'reason': 'launch dimension 的范围尚未证明。',
            'expression': expression,
        }
    if value.minimum < 1:
        return {
            'status': 'unknown',
            'range': value.to_dict(),
            'reason': 'launch dimension 可能为零或负数。',
            'expression': expression,
        }
    return {
        'status': 'observed',
        'range': value.to_dict(),
        'reason': None,
        'expression': expression,
    }


def _builtin_name(expression: object) -> str | None:
    if not isinstance(expression, dict):
        return None
    kind = expression.get('kind')
    if kind == 'variable':
        name = expression.get('name')
        if isinstance(name, str):
            for builtin in _BUILTIN_NAMES:
                if name == builtin or name.startswith(f'{builtin}.'):
                    return name
    if kind == 'call':
        function = expression.get('function')
        if isinstance(function, str):
            for builtin in _BUILTIN_NAMES:
                if builtin in function:
                    return function
    for key in ('value', 'left', 'right', 'tensor', 'index'):
        nested = _builtin_name(expression.get(key))
        if nested is not None:
            return nested
    return None


def summarize_launch(
    launch: dict[str, object], *, thread_indices: list[dict[str, object]]
) -> dict[str, object]:
    """Summarize geometry and recognized built-in indices without proving coverage."""
    grid = launch.get('grid')
    block = launch.get('block')
    grid_values = grid if isinstance(grid, list) else []
    block_values = block if isinstance(block, list) else []
    geometry = {
        'grid': [_dimension(value) for value in grid_values],
        'block': [_dimension(value) for value in block_values],
    }
    dimensions = [*geometry['grid'], *geometry['block']]
    geometry_status = (
        'observed'
        if dimensions
        and all(item['status'] == 'observed' for item in dimensions)
        else 'unknown'
    )
    indices: list[dict[str, object]] = []
    seen: set[str] = set()
    for expression in thread_indices:
        name = _builtin_name(expression)
        if name is None or name in seen:
            continue
        seen.add(name)
        indices.append(
            {
                'name': name,
                'status': 'unknown',
                'reason': 'thread/block index 与 launch geometry 的覆盖关系尚未证明。',
                'expression': expression,
            }
        )
    return {
        'kind': 'launch-contract',
        'launch_id': launch.get('launch_id'),
        'kernel': launch.get('kernel'),
        'location': launch.get('location'),
        'geometry': geometry,
        'geometry_status': geometry_status,
        'thread_indices': indices,
        'coverage': {
            'status': 'unknown',
            'reason': '线程索引覆盖和边界关系尚未证明。',
        },
    }
