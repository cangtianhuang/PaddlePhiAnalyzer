import json
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.runtime.schema_registry import (
    SCHEMA_GROUPS,
    all_schema_paths,
    schema_path,
)

PROJECT_ROOT = Path(__file__).parents[2]


def test_schema_registry_finds_all_versioned_contracts():
    paths = all_schema_paths(PROJECT_ROOT)

    assert len(paths) == 32
    assert {path.parent.name for path in paths} == set(SCHEMA_GROUPS)
    assert (
        schema_path(PROJECT_ROOT, 'runtime', 'session-v1.schema.json') in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'runtime', 'artifact-v1.schema.json') in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'runtime', 'objective-v1.schema.json')
        in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'runtime', 'session-v2.schema.json') in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'analysis', 'proof-v2.schema.json') in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'runtime', 'external-contract-v1.schema.json')
        in paths
    )
    assert (
        schema_path(
            PROJECT_ROOT,
            'runtime',
            'external-contract-review-v1.schema.json',
        )
        in paths
    )
    assert (
        schema_path(
            PROJECT_ROOT,
            'analysis',
            'boundary-contracts-v1.schema.json',
        )
        in paths
    )
    assert (
        schema_path(
            PROJECT_ROOT,
            'analysis',
            'symbolic-paths-v1.schema.json',
        )
        in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'analysis', 'function-model-v1.schema.json')
        in paths
    )
    assert (
        schema_path(
            PROJECT_ROOT,
            'analysis',
            'dependency-closure-v1.schema.json',
        )
        in paths
    )
    assert (
        schema_path(PROJECT_ROOT, 'runtime', 'evidence-conflict-v1.schema.json')
        in paths
    )
    assert (
        schema_path(
            PROJECT_ROOT, 'runtime', 'evidence-reconciliation-v1.schema.json'
        )
        in paths
    )


def test_all_schemas_are_valid_and_have_unique_ids():
    ids = []
    for path in all_schema_paths(PROJECT_ROOT):
        schema = json.loads(path.read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
        ids.append(schema['$id'])

    assert len(ids) == len(set(ids))


def test_workspace_environment_matches_its_schema():
    schema = json.loads(
        schema_path(
            PROJECT_ROOT,
            'runtime',
            'workspace-environment-v1.schema.json',
        ).read_text(encoding='utf-8')
    )
    environment = json.loads(
        PROJECT_ROOT.joinpath(
            'configs', 'workspace-environment.json'
        ).read_text(encoding='utf-8')
    )

    Draft202012Validator(schema).validate(environment)
