import json

import pytest

from paddle_phi_analyzer.frontend.target import (
    TargetDescriptorError,
    descriptor_from_path,
    load_target_descriptor,
)


def test_descriptor_from_absolute_file_path_is_project_relative(tmp_path):
    source = tmp_path / 'src' / 'kernel.cu'
    source.parent.mkdir()
    source.write_text('__global__ void kernel() {}\n', encoding='utf-8')

    descriptor = descriptor_from_path(
        source,
        project_root=tmp_path,
        target_id='fixture-kernel',
    )

    assert descriptor.kind == 'file'
    assert descriptor.path == source
    assert descriptor.to_dict(tmp_path)['path'] == 'src/kernel.cu'


def test_descriptor_from_path_rejects_outside_project(tmp_path):
    outside = tmp_path.parent / 'outside.cu'
    outside.write_text('', encoding='utf-8')

    with pytest.raises(TargetDescriptorError, match='项目目录内'):
        descriptor_from_path(outside, project_root=tmp_path)


def test_descriptor_from_path_generates_safe_id_for_arbitrary_name(tmp_path):
    source = tmp_path / '包含 空格.py'
    source.write_text('', encoding='utf-8')

    first = descriptor_from_path(source, project_root=tmp_path)
    second = descriptor_from_path(source, project_root=tmp_path)

    assert first.target_id == second.target_id
    assert first.target_id.startswith('target-')


def test_load_directory_descriptor_rejects_kernel_only_fields(tmp_path):
    target_path = tmp_path / 'target.json'
    target_path.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'target_id': 'source-tree',
                'kind': 'directory',
                'path': '.',
                'language': 'cpp',
                'backend': 'GPU',
            }
        ),
        encoding='utf-8',
    )

    with pytest.raises(TargetDescriptorError, match='非 kernel'):
        load_target_descriptor(target_path, project_root=tmp_path)
