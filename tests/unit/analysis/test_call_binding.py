# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

from paddle_phi_analyzer.analysis.call_binding import (
    bind_argument_type_sets,
    bind_call_parameters,
    locate_calls,
)


def _node(
    kind, *, children=(), name=None, referenced_name=None, type_name=None
):
    return {
        'kind': kind,
        'name': name,
        'referenced_name': referenced_name,
        'type_name': type_name,
        'location': None,
        'children': list(children),
    }


def _at(node, root: Path, line: int, column: int):
    node['location'] = {
        'file': str(root / 'paddle/test.cc'),
        'line': line,
        'column': column,
    }
    return node


def test_locates_normal_call_and_binds_arguments(tmp_path):
    callee = _node('DeclRefExpr', referenced_name='Read')
    call = _at(
        _node(
            'CallExpr',
            children=(
                callee,
                _node(
                    'DeclRefExpr', referenced_name='stream', type_name='Stream'
                ),
                _node(
                    'DeclRefExpr', referenced_name='size', type_name='size_t'
                ),
            ),
            type_name='void',
        ),
        tmp_path,
        10,
        3,
    )

    located = locate_calls(
        _node('FunctionDecl', children=(call,)),
        paddle_root=tmp_path,
        function='Read',
        locations=[{'path': 'paddle/test.cc', 'line': 10, 'column': 3}],
    )[0]
    bound = bind_call_parameters(
        located,
        [
            {
                'model_id': 'model-1',
                'signature': 'void (Stream, size_t)',
                'parameters': [
                    {'name': 'input', 'type': 'Stream'},
                    {'name': 'bytes', 'type': 'size_t'},
                ],
            }
        ],
    )

    assert bound['status'] == 'bound'
    assert [item['expression'] for item in bound['arguments']] == [
        'stream',
        'size',
    ]
    assert [item['parameter_name'] for item in bound['arguments']] == [
        'input',
        'bytes',
    ]


def test_binds_persisted_argument_type_sets():
    bindings = bind_argument_type_sets(
        [['Stream', 'size_t'], ['Stream', 'size_t']],
        [
            {
                'model_id': 'model-1',
                'signature': 'void (Stream, size_t)',
                'parameters': [
                    {'name': 'input', 'type': 'Stream'},
                    {'name': 'bytes', 'type': 'size_t'},
                ],
            }
        ],
    )

    assert [item['status'] for item in bindings] == ['bound', 'bound']
    assert [item['parameter_name'] for item in bindings[0]['arguments']] == [
        'input',
        'bytes',
    ]
    assert [item['type_match'] for item in bindings[0]['arguments']] == [
        'exact',
        'exact',
    ]


def test_binds_persisted_result_type_sets():
    bindings = bind_argument_type_sets(
        [['int']],
        [
            {
                'model_id': 'model-int',
                'signature': 'int (int)',
                'return_type': 'int',
                'parameters': [{'name': 'value', 'type': 'int'}],
            }
        ],
        result_type_sets=['int'],
    )

    assert bindings[0]['status'] == 'bound'
    assert bindings[0]['return_binding']['type_match'] == 'exact'


def test_rejects_same_arity_when_argument_type_is_incompatible():
    bindings = bind_argument_type_sets(
        [['std::string']],
        [
            {
                'model_id': 'model-1',
                'signature': 'void (size_type)',
                'parameters': [{'name': 'count', 'type': 'size_type'}],
            }
        ],
    )

    assert bindings[0]['status'] == 'arguments_only'
    assert bindings[0]['reason'] == '调用实参与函数模型参数类型不兼容。'


def test_matches_standard_integer_aliases():
    bindings = bind_argument_type_sets(
        [['uint64_t']],
        [
            {
                'model_id': 'model-resize',
                'signature': 'void (size_type)',
                'parameters': [{'name': 'count', 'type': 'size_type'}],
            }
        ],
    )

    assert bindings[0]['status'] == 'bound'
    assert bindings[0]['arguments'][0]['type_match'] == 'implicit'


def test_allows_dependent_argument_and_qualified_type_names():
    bindings = bind_argument_type_sets(
        [['const phi::GPUContext', 'const DenseTensor', '<dependent type>']],
        [
            {
                'model_id': 'model-1',
                'signature': 'void (const GPUContext &, const DenseTensor &, Place)',
                'parameters': [
                    {'name': 'context', 'type': 'const GPUContext &'},
                    {'name': 'tensor', 'type': 'const DenseTensor &'},
                    {'name': 'place', 'type': 'Place'},
                ],
            }
        ],
    )

    assert bindings[0]['status'] == 'bound'
    assert [item['type_match'] for item in bindings[0]['arguments']] == [
        'implicit',
        'implicit',
        'unknown',
    ]


def test_source_template_parameter_is_unknown_instead_of_incompatible():
    bindings = bind_argument_type_sets(
        [['const Context']],
        [
            {
                'model_id': 'model-cast',
                'signature': 'void (const GPUContext &)',
                'parameters': [
                    {'name': 'context', 'type': 'const GPUContext &'}
                ],
            }
        ],
        source_template_parameters=('Context',),
    )

    assert bindings[0]['status'] == 'bound'
    assert bindings[0]['arguments'][0]['type_match'] == 'unknown'


def test_dependent_argument_prefers_generic_template_model():
    bindings = bind_argument_type_sets(
        [['const Context']],
        [
            {
                'model_id': 'model-concrete',
                'signature': 'void (const CPUContext &)',
                'parameters': [
                    {'name': 'context', 'type': 'const CPUContext &'}
                ],
            },
            {
                'model_id': 'model-generic',
                'signature': 'void (const Context &)',
                'template_parameters': ['Context'],
                'parameters': [{'name': 'context', 'type': 'const Context &'}],
            },
        ],
        source_template_parameters=('Context',),
    )

    assert bindings[0]['status'] == 'bound'
    assert bindings[0]['callee_models'] == [
        {'model_id': 'model-generic', 'signature': 'void (const Context &)'}
    ]


def test_argument_types_select_same_arity_overload():
    bindings = bind_argument_type_sets(
        [['float']],
        [
            {
                'model_id': 'model-int',
                'signature': 'void (int)',
                'parameters': [{'name': 'value', 'type': 'int'}],
            },
            {
                'model_id': 'model-float',
                'signature': 'void (float)',
                'parameters': [{'name': 'value', 'type': 'float'}],
            },
        ],
    )

    assert bindings[0]['status'] == 'bound'
    assert bindings[0]['callee_models'] == [
        {'model_id': 'model-float', 'signature': 'void (float)'}
    ]


def test_member_call_keeps_receiver_separate(tmp_path):
    receiver = _node(
        'DeclRefExpr', referenced_name='out', type_name='DenseTensor *'
    )
    member = _node('MemberExpr', name='dtype', children=(receiver,))
    call = _at(
        _node('CXXMemberCallExpr', children=(member,), type_name='DataType'),
        tmp_path,
        12,
        5,
    )

    located = locate_calls(
        _node('FunctionDecl', children=(call,)),
        paddle_root=tmp_path,
        function='dtype',
        locations=[{'path': 'paddle/test.cc', 'line': 12, 'column': 5}],
    )[0]
    bound = bind_call_parameters(
        located,
        [
            {
                'model_id': 'model-1',
                'signature': 'DataType ()',
                'parameters': [],
            }
        ],
    )

    assert bound['status'] == 'bound'
    assert bound['receiver']['expression'] == 'out'
    assert bound['arguments'] == []


def test_binds_call_result_to_model_return_type():
    bound = bind_call_parameters(
        {
            'status': 'located',
            'result_type': 'DenseTensor',
            'arguments': [],
        },
        [
            {
                'model_id': 'model-tensor',
                'signature': 'DenseTensor ()',
                'return_type': 'DenseTensor',
                'parameters': [],
            }
        ],
    )

    assert bound['status'] == 'bound'
    assert bound['return_binding'] == {
        'status': 'bound',
        'source_type': 'DenseTensor',
        'return_types': ['DenseTensor'],
        'type_match': 'exact',
    }


def test_result_type_selects_same_argument_overload():
    bound = bind_call_parameters(
        {
            'status': 'located',
            'result_type': 'float',
            'arguments': [
                {
                    'index': 0,
                    'expression': 'value',
                    'source_type': 'int',
                }
            ],
        },
        [
            {
                'model_id': 'model-int-result',
                'signature': 'int (int)',
                'return_type': 'int',
                'parameters': [{'name': 'value', 'type': 'int'}],
            },
            {
                'model_id': 'model-float-result',
                'signature': 'float (int)',
                'return_type': 'float',
                'parameters': [{'name': 'value', 'type': 'int'}],
            },
        ],
    )

    assert bound['status'] == 'bound'
    assert bound['callee_models'] == [
        {'model_id': 'model-float-result', 'signature': 'float (int)'}
    ]
    assert bound['return_binding']['type_match'] == 'exact'


def test_same_return_type_overloads_remain_ambiguous():
    bound = bind_call_parameters(
        {
            'status': 'located',
            'result_type': 'DenseTensor',
            'arguments': [],
        },
        [
            {
                'model_id': 'model-one',
                'signature': 'DenseTensor ()',
                'return_type': 'DenseTensor',
                'parameters': [],
            },
            {
                'model_id': 'model-two',
                'signature': 'DenseTensor () const',
                'return_type': 'DenseTensor',
                'parameters': [],
            },
        ],
    )

    assert bound['status'] == 'bound'
    assert bound['return_binding']['status'] == 'ambiguous'
    assert bound['return_binding']['type_match'] == 'ambiguous'


def test_rejects_incompatible_call_result_type():
    bound = bind_call_parameters(
        {
            'status': 'located',
            'result_type': 'DenseTensor',
            'arguments': [],
        },
        [
            {
                'model_id': 'model-void',
                'signature': 'void ()',
                'return_type': 'void',
                'parameters': [],
            }
        ],
    )

    assert bound['status'] == 'arguments_only'
    assert bound['return_binding']['status'] == 'incompatible'
    assert bound['return_binding']['type_match'] == 'none'


def test_dependent_call_result_remains_unknown():
    bound = bind_call_parameters(
        {
            'status': 'located',
            'result_type': '<dependent type>',
            'arguments': [],
        },
        [
            {
                'model_id': 'model-dependent',
                'signature': 'T ()',
                'return_type': 'T',
                'template_parameters': ['T'],
                'parameters': [],
            }
        ],
        source_template_parameters=('T',),
    )

    assert bound['status'] == 'bound'
    assert bound['return_binding']['status'] == 'unknown'
    assert bound['return_binding']['type_match'] == 'unknown'


def test_missing_return_contract_remains_unknown():
    bound = bind_call_parameters(
        {
            'status': 'located',
            'result_type': 'DenseTensor',
            'arguments': [],
        },
        [
            {
                'model_id': 'model-without-contract',
                'signature': '<unparsed>',
                'parameters': [],
            }
        ],
    )

    assert bound['status'] == 'bound'
    assert bound['return_binding']['status'] == 'unknown'
    assert bound['return_binding']['type_match'] == 'unknown'


def test_constructor_uses_all_children_as_arguments(tmp_path):
    call = _at(
        _node(
            'CXXConstructExpr',
            children=(
                _node('DeclRefExpr', referenced_name='path'),
                _node('DeclRefExpr', referenced_name='binary'),
            ),
            type_name='std::ifstream',
        ),
        tmp_path,
        15,
        7,
    )

    located = locate_calls(
        _node('FunctionDecl', children=(call,)),
        paddle_root=tmp_path,
        function='std::ifstream::<constructor>',
        locations=[{'path': 'paddle/test.cc', 'line': 15, 'column': 7}],
    )[0]

    assert located['status'] == 'located'
    assert [item['expression'] for item in located['arguments']] == [
        'path',
        'binary',
    ]


def test_prefers_instantiated_call_at_same_location(tmp_path):
    location = {'path': 'paddle/test.cc', 'line': 20, 'column': 3}
    calls = []
    for result_type, argument_type in (
        ('<dependent type>', 'T'),
        ('void', 'float'),
    ):
        calls.append(
            _at(
                _node(
                    'CallExpr',
                    children=(
                        _node('DeclRefExpr', referenced_name='Cast'),
                        _node(
                            'DeclRefExpr',
                            referenced_name='value',
                            type_name=argument_type,
                        ),
                    ),
                    type_name=result_type,
                ),
                tmp_path,
                20,
                3,
            )
        )

    located = locate_calls(
        _node('FunctionDecl', children=calls),
        paddle_root=tmp_path,
        function='Cast',
        locations=[location],
    )[0]

    assert located['status'] == 'located'
    assert located['result_type'] == 'void'
    assert located['arguments'][0]['source_type'] == 'float'


def test_keeps_different_best_interpretations_ambiguous(tmp_path):
    calls = []
    for name in ('left', 'right'):
        calls.append(
            _at(
                _node(
                    'CallExpr',
                    children=(
                        _node('DeclRefExpr', referenced_name='Use'),
                        _node(
                            'DeclRefExpr',
                            referenced_name=name,
                            type_name='int',
                        ),
                    ),
                    type_name='void',
                ),
                tmp_path,
                25,
                3,
            )
        )

    located = locate_calls(
        _node('FunctionDecl', children=calls),
        paddle_root=tmp_path,
        function='Use',
        locations=[{'path': 'paddle/test.cc', 'line': 25, 'column': 3}],
    )[0]

    assert located['status'] == 'ambiguous'
    assert len(located['alternatives']) == 2
