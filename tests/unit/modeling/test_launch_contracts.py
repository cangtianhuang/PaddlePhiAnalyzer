from paddle_phi_analyzer.modeling.launch_contracts import summarize_launch


def _integer(value: int):
    return {
        'kind': 'integer',
        'value': value,
        'integer_safety': {
            'status': 'proved',
            'mathematical_range': {'min': value, 'max': value},
        },
    }


def test_launch_contract_records_positive_geometry_and_unknown_index_coverage():
    record = summarize_launch(
        {
            'launch_id': 'launch-1',
            'kernel': 'DeviceKernel',
            'grid': [_integer(4)],
            'block': [_integer(32)],
            'location': {'path': 'kernel.cu', 'line': 7, 'column': 2},
        },
        thread_indices=[
            {'kind': 'variable', 'name': 'threadIdx.x'},
            {'kind': 'variable', 'name': 'blockIdx.x'},
        ],
    )

    assert record['geometry_status'] == 'observed'
    assert record['geometry']['grid'][0]['status'] == 'observed'
    assert record['geometry']['block'][0]['range'] == {'min': 32, 'max': 32}
    assert {item['name'] for item in record['thread_indices']} == {
        'threadIdx.x',
        'blockIdx.x',
    }
    assert all(item['status'] == 'unknown' for item in record['thread_indices'])


def test_nonpositive_or_dynamic_geometry_stays_unknown():
    record = summarize_launch(
        {
            'launch_id': 'launch-2',
            'kernel': 'DeviceKernel',
            'grid': [{'kind': 'variable', 'name': 'blocks'}],
            'block': [_integer(0)],
            'location': None,
        },
        thread_indices=[],
    )

    assert record['geometry_status'] == 'unknown'
    assert record['geometry']['grid'][0]['status'] == 'unknown'
    assert record['geometry']['block'][0]['reason']
