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
