import pytest

from paddle_phi_analyzer.frontend.file_inventory import (
    InventoryError,
    build_inventory,
)
from paddle_phi_analyzer.frontend.target import descriptor_from_path


def test_inventory_is_sorted_and_records_hashes(tmp_path):
    root = tmp_path / 'src'
    root.mkdir()
    (root / 'b.py').write_text('print(2)\n', encoding='utf-8')
    (root / 'a.cu').write_text('__global__ void k() {}\n', encoding='utf-8')
    (root / 'blob.bin').write_bytes(b'\x00\x01')
    (root / '.git').mkdir()
    (root / '.git' / 'ignored').write_text('ignored', encoding='utf-8')

    descriptor = descriptor_from_path(root, project_root=tmp_path)
    inventory = build_inventory(descriptor, project_root=tmp_path)
    paths = [item['path'] for item in inventory.to_dict(tmp_path)['entries']]

    assert paths == ['src/a.cu', 'src/b.py', 'src/blob.bin']
    assert inventory.entries[0].language == 'cuda'
    assert inventory.entries[1].line_count == 2
    assert inventory.entries[2].line_count is None
    assert inventory.truncated is False


def test_inventory_reports_file_budget_without_partial_extra_entry(tmp_path):
    (tmp_path / 'a.txt').write_text('a', encoding='utf-8')
    (tmp_path / 'b.txt').write_text('b', encoding='utf-8')
    descriptor = descriptor_from_path(tmp_path, project_root=tmp_path)

    inventory = build_inventory(
        descriptor,
        project_root=tmp_path,
        max_files=1,
    )

    assert len(inventory.entries) == 1
    assert inventory.truncated is True
    assert inventory.diagnostics[0]['code'] == 'file-budget-exhausted'


def test_inventory_rejects_invalid_budget(tmp_path):
    source = tmp_path / 'a.py'
    source.write_text('', encoding='utf-8')
    descriptor = descriptor_from_path(source, project_root=tmp_path)

    with pytest.raises(InventoryError, match='预算必须为正数'):
        build_inventory(descriptor, project_root=tmp_path, max_files=0)


def test_inventory_ignores_workspace_outputs_and_honors_file_language(tmp_path):
    source = tmp_path / 'source.custom'
    source.write_text('print("ok")\n', encoding='utf-8')
    workspace = tmp_path / '.workspace'
    workspace.mkdir()
    (workspace / 'generated.json').write_text('{}\n', encoding='utf-8')

    directory_inventory = build_inventory(
        descriptor_from_path(tmp_path, project_root=tmp_path),
        project_root=tmp_path,
    )
    file_inventory = build_inventory(
        descriptor_from_path(
            source,
            project_root=tmp_path,
            language='python',
        ),
        project_root=tmp_path,
    )

    assert [entry.path for entry in directory_inventory.entries] == [source]
    assert file_inventory.entries[0].language == 'python'
