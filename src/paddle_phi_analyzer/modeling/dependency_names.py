"""Shared name aliases for FunctionModel and Trusted Contract matching."""

from __future__ import annotations


def dependency_name_keys(value: object) -> tuple[str, ...]:
    """Return conservative aliases that may identify one dependency target."""
    if not isinstance(value, str) or not value:
        return ()
    names = {value}
    if value.startswith('construct:'):
        names.add(value.removeprefix('construct:'))
    if value.startswith('member:'):
        names.add(value.removeprefix('member:'))
    if value.endswith('::<constructor>'):
        base = value.removesuffix('::<constructor>')
        names.add(base)
        names.add('construct:' + base)
    base = value.removeprefix('construct:').removeprefix('member:')
    names.add(base)
    parts = [part for part in base.split('::') if part]
    if len(parts) >= 2 and parts[-1] == parts[-2]:
        # Constructor models use T::T while call sites use construct:T.
        names.add('::'.join(parts[:-1]))
    for index in range(len(parts)):
        suffix = '::'.join(parts[index:])
        if suffix.startswith('<'):
            continue
        names.add(suffix)
    return tuple(sorted(name for name in names if name))
