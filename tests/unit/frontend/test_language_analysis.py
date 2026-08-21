import json

from paddle_phi_analyzer.frontend.language_analysis import analyze_file


def test_python_frontend_records_ast_facts(tmp_path):
    source = tmp_path / 'example.py'
    source.write_text(
        'import os\n\ndef f(value):\n    return len(value)\n',
        encoding='utf-8',
    )

    result = analyze_file(source, language='python')

    assert result.parse_status == 'parsed'
    assert result.facts['function_count'] == 1
    assert result.facts['call_count'] == 1
    assert result.diagnostics == ()


def test_python_frontend_preserves_syntax_error_as_gap(tmp_path):
    source = tmp_path / 'broken.py'
    source.write_text('def broken(:\n', encoding='utf-8')

    result = analyze_file(source, language='python')

    assert result.parse_status == 'error'
    assert result.diagnostics[0]['code'] == 'python-syntax-error'
    assert result.gaps[0]['code'] == 'syntax-tree-unavailable'


def test_structured_frontend_parses_json_and_reports_invalid_toml(tmp_path):
    json_source = tmp_path / 'data.json'
    json_source.write_text(json.dumps({'items': [1, 2]}), encoding='utf-8')
    toml_source = tmp_path / 'broken.toml'
    toml_source.write_text('value = [', encoding='utf-8')

    parsed = analyze_file(json_source, language='json')
    failed = analyze_file(toml_source, language='toml')

    assert parsed.parse_status == 'parsed'
    assert parsed.facts['root_kind'] == 'dict'
    assert failed.parse_status == 'error'
    assert failed.diagnostics[0]['code'] == 'toml-parse-error'


def test_c_family_frontend_records_lexical_facts_and_registrations(tmp_path):
    source = tmp_path / 'fixture.cu'
    source.write_text(
        '#include "x.h"\n'
        'void f(Tensor x) { x.numel(); cudaMemcpy(); }\n'
        'kernel<<<1, 1>>>();\n'
        'PD_REGISTER_KERNEL(foo, GPU, ALL_LAYOUT, phi::FooKernel, float) {}\n',
        encoding='utf-8',
    )

    result = analyze_file(source, language='cuda')

    assert result.parse_status == 'lexical'
    assert result.facts['includes'] == ['x.h']
    assert result.facts['kernel_launch_count'] == 1
    assert result.facts['tensor_query_count'] == 1
    assert result.facts['memory_operation_count'] == 1
    assert result.facts['kernel_registration_count'] == 1
    assert result.gaps[0]['code'] == 'compile-command-required'


def test_unknown_language_remains_unsupported(tmp_path):
    source = tmp_path / 'data.bin'
    source.write_bytes(b'\x00')

    result = analyze_file(source, language='unknown')

    assert result.parse_status == 'unsupported'
    assert result.gaps[0]['code'] == 'language-frontend-unavailable'
