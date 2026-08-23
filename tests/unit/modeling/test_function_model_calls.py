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

from paddle_phi_analyzer.frontend.clang_ast import AstNode, SourceLocation
from paddle_phi_analyzer.modeling.function_model import (
    _bind_argument_type_sets,
    _call_records,
    _declared_return_type,
    _return_binding,
)


def _node(
    kind: str,
    *,
    name: str | None = None,
    referenced_name: str | None = None,
    type_name: str | None = None,
    children: tuple[AstNode, ...] = (),
) -> AstNode:
    return AstNode(
        kind=kind,
        node_id=None,
        name=name,
        type_name=type_name,
        value=None,
        opcode=None,
        cast_kind=None,
        value_category=None,
        referenced_name=referenced_name,
        referenced_kind=None,
        has_else=False,
        location=SourceLocation('/paddle/cast.cu', 10, 1),
        children=children,
    )


def test_dependent_member_call_does_not_use_argument_as_function_name():
    dependent_call = _node(
        'CallExpr',
        children=(
            _node(
                'CXXDependentScopeMemberExpr',
                children=(_node('DeclRefExpr', referenced_name='dev_ctx'),),
            ),
            _node('DeclRefExpr', referenced_name='dev_ctx'),
        ),
    )
    member_call = _node(
        'CXXMemberCallExpr',
        children=(
            _node(
                'MemberExpr',
                name='GetPlace',
                children=(_node('DeclRefExpr', referenced_name='dev_ctx'),),
            ),
        ),
    )

    records = _call_records(
        _node('FunctionDecl', children=(dependent_call, member_call)),
        Path('/paddle'),
    )

    assert {record['function'] for record in records} == {
        '<unknown>',
        'GetPlace',
    }
    assert all(record['function'] != 'dev_ctx' for record in records)


def test_call_records_preserve_constructor_and_result_types():
    constructor = _node(
        'CXXConstructExpr',
        type_name='DenseTensor',
        children=(_node('DeclRefExpr', referenced_name='shape'),),
    )
    records = _call_records(
        _node('FunctionDecl', children=(constructor,)),
        Path('/paddle'),
    )

    assert records == [
        {
            'function': 'DenseTensor::<constructor>',
            'kind': 'CXXConstructExpr',
            'resolved': True,
            'location': {'path': 'cast.cu', 'line': 10, 'column': 1},
            'receiver_type': None,
            'argument_types': [None],
            'result_type': 'DenseTensor',
        }
    ]


def test_template_parameter_is_unknown_instead_of_incompatible():
    bindings = _bind_argument_type_sets(
        [['const GPUContext']],
        [
            {
                'model_id': 'model-copy',
                'signature': 'void (const Context &)',
                'template_parameters': ['Context'],
                'parameters': [{'name': 'context', 'type': 'const Context &'}],
            }
        ],
    )

    assert bindings[0]['status'] == 'bound'
    assert bindings[0]['arguments'][0]['type_match'] == 'unknown'


def test_persisted_call_binding_matches_result_type():
    bindings = _bind_argument_type_sets(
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


def test_function_type_return_is_parsed_without_guessing():
    assert _declared_return_type('DenseTensor (const DenseTensor &)') == (
        'DenseTensor'
    )
    assert _declared_return_type('void () const') == 'void'
    assert _declared_return_type('<unknown>') is None


def test_return_binding_preserves_unknown_model_return_type():
    binding = _return_binding(
        'DenseTensor',
        [
            {
                'model_id': 'model-unknown',
                'signature': '<unparsed>',
                'return_type': '<unknown>',
                'parameters': [],
            }
        ],
    )

    assert binding['status'] == 'unknown'
    assert binding['type_match'] == 'unknown'


def test_return_binding_rejects_incompatible_model():
    binding = _return_binding(
        'DenseTensor',
        [
            {
                'model_id': 'model-int',
                'signature': 'int ()',
                'return_type': 'int',
                'parameters': [],
            }
        ],
    )

    assert binding['status'] == 'incompatible'
    assert binding['type_match'] == 'none'


def test_return_binding_uses_signature_when_contract_field_is_absent():
    binding = _return_binding(
        'DenseTensor',
        [
            {
                'model_id': 'model-tensor',
                'signature': 'DenseTensor ()',
                'parameters': [],
            }
        ],
    )

    assert binding['status'] == 'bound'
    assert binding['type_match'] == 'exact'
