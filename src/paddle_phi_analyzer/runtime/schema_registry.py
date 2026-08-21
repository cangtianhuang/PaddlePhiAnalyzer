"""Locations of the versioned JSON contracts shipped by the project."""

from pathlib import Path

SCHEMA_GROUPS: dict[str, str] = {
    'runtime': 'runtime',
    'frontend': 'frontend',
    'modeling': 'modeling',
    'analysis': 'analysis',
    'reporting': 'reporting',
}


def schema_path(project_root: Path, group: str, name: str) -> Path:
    """Return one checked-in schema without requiring callers to know layout."""
    try:
        directory = SCHEMA_GROUPS[group]
    except KeyError as error:
        raise ValueError(f'unknown schema group: {group}') from error
    if not name.endswith('.schema.json') or Path(name).name != name:
        raise ValueError(f'invalid schema name: {name}')
    return project_root / 'schemas' / 'phi-boundary' / directory / name


def all_schema_paths(project_root: Path) -> tuple[Path, ...]:
    """Return all shipped schemas in stable order."""
    root = project_root / 'schemas' / 'phi-boundary'
    return tuple(sorted(root.rglob('*.schema.json')))
