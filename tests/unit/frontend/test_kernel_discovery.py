import json
from pathlib import Path

from jsonschema import Draft202012Validator

from paddle_phi_analyzer.frontend.file_inventory import build_inventory
from paddle_phi_analyzer.frontend.kernel_discovery import (
    discover_kernels,
    target_from_variant,
)
from paddle_phi_analyzer.frontend.target import descriptor_from_path

PROJECT_ROOT = Path(__file__).parents[3]


def test_kernel_discovery_returns_stable_generic_targets(tmp_path):
    source = tmp_path / 'registrations.cu'
    source.write_text(
        (PROJECT_ROOT / 'tests/fixtures/registrations.cu').read_text(
            encoding='utf-8'
        ),
        encoding='utf-8',
    )
    inventory = build_inventory(
        descriptor_from_path(tmp_path, project_root=tmp_path),
        project_root=tmp_path,
    )

    first = discover_kernels(inventory, project_root=tmp_path)
    second = discover_kernels(inventory, project_root=tmp_path)
    record = first.to_dict(tmp_path)
    schema = json.loads(
        (
            PROJECT_ROOT
            / 'schemas/phi-boundary/frontend/kernel-discovery-v1.schema.json'
        ).read_text(encoding='utf-8')
    )

    assert first.variants == second.variants
    assert len(record['variants']) == 4
    assert len(record['targets']) == 4
    assert record['variants'][0]['source'] == 'registrations.cu'
    assert record['targets'][0]['rule_set'] == 'generic-kernel-v1'
    assert record['diagnostics'][0]['source'] == 'registrations.cu'
    Draft202012Validator(schema).validate(record)


def test_target_from_variant_is_explicit_and_never_load_rule(tmp_path):
    source = tmp_path / 'one.cu'
    source.write_text(
        'PD_REGISTER_KERNEL(foo, GPU, ALL_LAYOUT, phi::FooKernel, float) {}\n',
        encoding='utf-8',
    )
    inventory = build_inventory(
        descriptor_from_path(source, project_root=tmp_path),
        project_root=tmp_path,
    )
    discovery = discover_kernels(inventory, project_root=tmp_path)
    target = target_from_variant(discovery.variants[0], project_root=tmp_path)

    assert target.kernel_name == 'foo'
    assert target.rule_set == 'generic-kernel-v1'
    assert target.entry == 'phi::FooKernel'
    assert target.to_dict(tmp_path)['kernel_name'] == 'foo'
