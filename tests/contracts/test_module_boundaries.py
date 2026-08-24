import ast
from pathlib import Path

SOURCE_ROOT = Path('src/paddle_phi_analyzer')
ALLOWED_DEPENDENCIES = {
    'frontend': {'canonical_io', 'domain', 'frontend'},
    'modeling': {'canonical_io', 'domain', 'frontend', 'modeling'},
    'analysis': {
        'canonical_io',
        'domain',
        'frontend',
        'modeling',
        'analysis',
    },
    'reporting': {
        'domain',
        'frontend',
        'modeling',
        'analysis',
        'reporting',
    },
    'runtime': {
        'canonical_io',
        'domain',
        'frontend',
        'modeling',
        'analysis',
        'reporting',
        'root',
        'runtime',
    },
}


def test_capability_packages_follow_dependency_direction():
    violations = []
    for package, allowed in ALLOWED_DEPENDENCIES.items():
        for path in sorted((SOURCE_ROOT / package).glob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.level != 2:
                    continue
                dependency = (node.module or '').split('.', maxsplit=1)[
                    0
                ] or 'root'
                if dependency not in allowed:
                    violations.append(f'{path}:{node.lineno} -> {dependency}')

    assert violations == []
