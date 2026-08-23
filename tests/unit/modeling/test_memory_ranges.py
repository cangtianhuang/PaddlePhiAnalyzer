from paddle_phi_analyzer.modeling.memory_ranges import summarize_memory_call


def _integer(
    value: int, *, minimum: int | None = None, maximum: int | None = None
):
    if minimum is None:
        minimum = value
    if maximum is None:
        maximum = value
    return {
        'kind': 'integer',
        'integer_safety': {
            'status': 'proved',
            'mathematical_range': {'min': minimum, 'max': maximum},
        },
    }


def test_cuda_memcpy_extracts_nonnegative_bytes_but_not_capacity():
    record = summarize_memory_call(
        {
            'target': 'cudaMemcpy',
            'short_name': 'cudaMemcpy',
            'category': 'memory',
            'arguments': [
                {'kind': 'opaque'},
                {'kind': 'opaque'},
                _integer(128),
            ],
            'location': {'path': 'kernel.cu', 'line': 4, 'column': 2},
        }
    )

    assert record is not None
    assert record['bytes']['status'] == 'observed'
    assert record['bytes']['range'] == {'min': 128, 'max': 128}
    assert record['offset']['status'] == 'unknown'
    assert record['capacity']['status'] == 'unknown'


def test_calloc_multiplies_two_observed_dimensions():
    record = summarize_memory_call(
        {
            'target': 'calloc',
            'short_name': 'calloc',
            'category': 'memory',
            'arguments': [_integer(4), _integer(8)],
            'location': None,
        }
    )

    assert record is not None
    assert record['bytes']['status'] == 'observed'
    assert record['bytes']['range'] == {'min': 32, 'max': 32}


def test_negative_or_unknown_memory_argument_stays_unknown():
    record = summarize_memory_call(
        {
            'target': 'malloc',
            'short_name': 'malloc',
            'category': 'memory',
            'arguments': [
                {
                    'kind': 'variable',
                    'integer_safety': {
                        'status': 'proved',
                        'mathematical_range': {'min': -1, 'max': 10},
                    },
                }
            ],
            'location': None,
        }
    )

    assert record is not None
    assert record['bytes']['status'] == 'unknown'
