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

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..frontend.clang_ast import AstNode, AstUnit, SourceLocation
from .ir import (
    Assign,
    Binary,
    BooleanType,
    Call,
    Cast,
    ExpressionStatement,
    Function,
    If,
    IntegerLiteral,
    IRExpression,
    IRStatement,
    IRType,
    Launch,
    Loop,
    MachineIntegerType,
    NodeMeta,
    NullPointerLiteral,
    Opaque,
    Return,
    SourceRef,
    StringLiteral,
    TensorQuery,
    TensorQueryKind,
    TensorType,
    Unary,
    UnknownType,
    Variable,
    VoidType,
)


@dataclass(frozen=True)
class LoweringResult:
    function: Function
    ast_kind_counts: dict[str, int]
    lowered_ast_kind_counts: dict[str, int]
    opaque_ast_kind_counts: dict[str, int]
    skipped_ast_kind_counts: dict[str, int]
    unaccounted_ast_kind_counts: dict[str, int]
    lowered_ast_kinds: tuple[str, ...]
    opaque_ast_kinds: tuple[str, ...]
    skipped_ast_kinds: tuple[str, ...]
    unaccounted_ast_kinds: tuple[str, ...]
    opaque_reasons: tuple[str, ...]
    skipped_reasons: tuple[str, ...]


def _clean_type(type_name: str) -> str:
    value = type_name.replace('const ', '').replace('volatile ', '')
    return value.replace('&', '').strip()


def _ir_type(type_name: str | None) -> IRType:
    if type_name is None:
        return UnknownType('<missing>')
    value = _clean_type(type_name)
    if value == 'void':
        return VoidType()
    if value == 'bool':
        return BooleanType()
    if 'Tensor' in value:
        return TensorType()
    if value in {'int', 'signed int', 'int32_t'}:
        return MachineIntegerType(32, True)
    if value in {'unsigned', 'unsigned int', 'uint32_t'}:
        return MachineIntegerType(32, False)
    if value in {
        'long',
        'long int',
        'long long',
        'long long int',
        'int64_t',
    }:
        return MachineIntegerType(64, True)
    if value in {
        'unsigned long',
        'unsigned long int',
        'unsigned long long',
        'unsigned long long int',
        'uint64_t',
        'size_t',
    }:
        return MachineIntegerType(64, False)
    return UnknownType(type_name)


class _Lowerer:
    _INTENTIONAL_SKIP_REASONS = {
        'AutoType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'BlockCommandComment': '这是源码注释，不会在运行时执行，因此只记录、不生成 IR',
        'BuiltinType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'DecltypeType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'ElaboratedType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'EnumType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'FullComment': '这是源码注释，不会在运行时执行，因此只记录、不生成 IR',
        'LValueReferenceType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'OverrideAttr': '这是声明属性，不会在运行时单独执行，因此只记录、不生成 IR',
        'ParagraphComment': '这是源码注释，不会在运行时执行，因此只记录、不生成 IR',
        'QualType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'RecordType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'SubstTemplateTypeParmType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'TemplateArgument': (
            '这是模板类型说明，不会在运行时执行，因此只记录、不生成 IR'
        ),
        'TemplateTypeParmType': (
            '这是模板类型说明，不会在运行时执行，因此只记录、不生成 IR'
        ),
        'TemplateSpecializationType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'TextComment': '这是源码注释，不会在运行时执行，因此只记录、不生成 IR',
        'TypeAliasDecl': '这是类型别名，不会在运行时执行，因此只记录、不生成 IR',
        'TypedefType': '这是类型说明，不会在运行时执行，因此只记录、不生成 IR',
        'UnusedAttr': '这是声明属性，不会在运行时单独执行，因此只记录、不生成 IR',
    }

    def __init__(self, unit: AstUnit, function: AstNode) -> None:
        self.unit = unit
        self.source = str(unit.source)
        self.function = function
        self.nodes = function.walk()
        self.lowered_nodes: set[int] = set()
        self.opaque_nodes: set[int] = set()
        self.skipped_nodes: set[int] = set()
        self.opaque_reasons: list[str] = []
        self.kind_counts = Counter(node.kind for node in self.nodes)

    def meta(
        self,
        node: AstNode,
        fallback: SourceLocation | None = None,
    ) -> NodeMeta:
        location = node.location or fallback
        return NodeMeta(
            source=SourceRef(
                file=(
                    location.file if location and location.file else self.source
                ),
                line=location.line if location else None,
                column=location.column if location else None,
            ),
            clang_type=node.type_name,
        )

    def mark(self, node: AstNode) -> None:
        self.lowered_nodes.add(id(node))

    def runtime_children(self, node: AstNode) -> tuple[AstNode, ...]:
        return tuple(
            child
            for child in node.children
            if child.kind not in self._INTENTIONAL_SKIP_REASONS
        )

    def counts_for(self, node_ids: set[int]) -> dict[str, int]:
        counts = Counter(
            node.kind for node in self.nodes if id(node) in node_ids
        )
        return dict(sorted(counts.items()))

    def skip_tree(self, node: AstNode) -> None:
        self.skipped_nodes.update(id(child) for child in node.walk())

    def opaque(
        self,
        node: AstNode,
        reason: str,
        children: tuple[IRExpression | Opaque, ...] = (),
    ) -> Opaque:
        message = f'{node.kind}: {reason}'
        self.opaque_reasons.append(message)
        self.opaque_nodes.update(
            id(child)
            for child in node.walk()
            if id(child) not in self.lowered_nodes
        )
        return Opaque(
            ast_kind=node.kind,
            reason=reason,
            children=children,
            meta=self.meta(node),
        )

    def expression(self, node: AstNode) -> IRExpression | Opaque:
        if (
            node.kind == 'StmtExpr'
            and len(node.children) == 1
            and node.children[0].kind == 'CompoundStmt'
        ):
            self.mark(node)
            compound = node.children[0]
            self.mark(compound)
            if not compound.children:
                return Call(
                    function='statement-expression',
                    arguments=(),
                    value_type=_ir_type(node.type_name),
                    meta=self.meta(node),
                )
            for child in compound.children[:-1]:
                self.statements(child)
            last = compound.children[-1]
            if last.kind.endswith('Expr') or last.kind.endswith('Operator'):
                return self.expression(last)
            self.statements(last)
            return Call(
                function='statement-expression',
                arguments=(),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if (
            node.kind == 'CallExpr'
            and node.children
            and node.children[0].kind == 'LambdaExpr'
        ):
            self.mark(node)
            self.skip_tree(node.children[0])
            return Call(
                function='generated-type-dispatch',
                arguments=(),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'IntegerLiteral':
            self.mark(node)
            return IntegerLiteral(
                value=int(node.value or '0', 0),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'CXXNullPtrLiteralExpr':
            self.mark(node)
            return NullPointerLiteral(
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'GNUNullExpr':
            self.mark(node)
            return NullPointerLiteral(
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'CXXBoolLiteralExpr':
            self.mark(node)
            raw_value = node.value
            boolean_value = (
                raw_value
                if isinstance(raw_value, bool)
                else str(raw_value or 'false').lower() == 'true'
            )
            return IntegerLiteral(
                value=int(boolean_value),
                value_type=BooleanType(),
                meta=self.meta(node),
            )
        if node.kind == 'StringLiteral':
            self.mark(node)
            return StringLiteral(
                value=node.value or '',
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'CXXThisExpr':
            self.mark(node)
            return Variable('this', _ir_type(node.type_name), self.meta(node))
        if node.kind == 'DeclRefExpr':
            self.mark(node)
            return Variable(
                name=node.referenced_name or node.name or '<unnamed>',
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'DependentScopeDeclRefExpr':
            self.mark(node)
            return Call(
                function='<dependent-ref>',
                arguments=tuple(
                    self.expression(child) for child in node.children
                ),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
                resolved=False,
            )
        if node.kind == 'UnresolvedLookupExpr':
            self.mark(node)
            return Variable(
                name=node.referenced_name or node.name or '<dependent>',
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if (
            node.kind in {'BinaryOperator', 'CompoundAssignOperator'}
            and len(node.children) == 2
        ):
            self.mark(node)
            return Binary(
                operator=node.opcode or '<missing>',
                left=self.expression(node.children[0]),
                right=self.expression(node.children[1]),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'UnaryOperator' and node.children:
            self.mark(node)
            return Unary(
                operator=node.opcode or '<missing>',
                value=self.expression(node.children[0]),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind in {
            'CStyleCastExpr',
            'CXXConstCastExpr',
            'CXXFunctionalCastExpr',
            'CXXReinterpretCastExpr',
            'CXXStaticCastExpr',
            'ImplicitCastExpr',
        } and self.runtime_children(node):
            children = self.runtime_children(node)
            self.mark(node)
            return Cast(
                value=self.expression(children[0]),
                target_type=_ir_type(node.type_name),
                explicit=node.kind != 'ImplicitCastExpr',
                cast_kind=node.cast_kind or '<missing>',
                meta=self.meta(node),
            )
        if node.kind == 'MemberExpr':
            self.mark(node)
            base = self.expression(node.children[0]) if node.children else None
            name = node.name or '<member>'
            return Call(
                function=f'member:{name}',
                arguments=(base,) if base is not None else (),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'CXXDependentScopeMemberExpr':
            self.mark(node)
            return Call(
                function=f'member:{node.name or "<dependent-member>"}',
                arguments=tuple(
                    self.expression(child) for child in node.children
                ),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
                resolved=False,
            )
        if node.kind == 'CXXMemberCallExpr' and node.children:
            member = node.children[0]
            if member.kind in {
                'MemberExpr',
                'CXXDependentScopeMemberExpr',
            }:
                self.mark(node)
                self.mark(member)
                tensor = (
                    self.expression(member.children[0])
                    if member.children
                    else None
                )
                arguments = tuple(
                    self.expression(child) for child in node.children[1:]
                )
                if member.name == 'numel' and tensor is not None:
                    return TensorQuery(
                        TensorQueryKind.NUMEL,
                        tensor,
                        None,
                        _ir_type(node.type_name),
                        self.meta(node),
                    )
                if member.name == 'dim' and tensor is not None:
                    index = arguments[0] if arguments else None
                    return TensorQuery(
                        TensorQueryKind.DIM,
                        tensor,
                        index,
                        _ir_type(node.type_name),
                        self.meta(node),
                    )
                function = (
                    self.unit.qualified_member_name(member)
                    or member.name
                    or '<dependent-member>'
                )
                return Call(
                    function=function,
                    arguments=((tensor,) if tensor is not None else ())
                    + arguments,
                    value_type=_ir_type(node.type_name),
                    meta=self.meta(node),
                    resolved=member.kind == 'MemberExpr',
                )
        if node.kind in {'CallExpr', 'CXXOperatorCallExpr'} and node.children:
            callee = node.children[0]
            function, resolved = self.called_target(callee)
            if function == '<unknown>':
                return self.opaque(node, '无法确定调用目标')
            self.mark(node)
            callee_argument = (
                (self.expression(callee),)
                if callee.kind
                in {
                    'DependentScopeDeclRefExpr',
                    'CXXDependentScopeMemberExpr',
                }
                else ()
            )
            return Call(
                function=function,
                arguments=callee_argument
                + tuple(self.expression(child) for child in node.children[1:]),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
                resolved=resolved,
            )
        if node.kind in {
            'CXXConstructExpr',
            'CXXTemporaryObjectExpr',
            'CXXUnresolvedConstructExpr',
        }:
            self.mark(node)
            return Call(
                function=f'construct:{node.canonical_type_name or node.type_name or "<unknown>"}',
                arguments=tuple(
                    self.expression(child) for child in node.children
                ),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
                resolved=node.kind != 'CXXUnresolvedConstructExpr',
            )
        if node.kind in {
            'CXXNewExpr',
            'CXXThrowExpr',
            'InitListExpr',
            'CXXStdInitializerListExpr',
            'UnaryExprOrTypeTraitExpr',
        }:
            self.mark(node)
            return Call(
                function=node.name or node.kind,
                arguments=tuple(
                    self.expression(child) for child in node.children
                ),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'ConditionalOperator' and len(node.children) == 3:
            self.mark(node)
            return Call(
                function='conditional',
                arguments=tuple(
                    self.expression(child) for child in node.children
                ),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if node.kind == 'LambdaExpr':
            self.skip_tree(node)
            return Call(
                function='lambda',
                arguments=(),
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
        if (
            node.kind
            in {
                'ParenExpr',
                'ExprWithCleanups',
                'MaterializeTemporaryExpr',
                'CXXDefaultArgExpr',
                'CXXBindTemporaryExpr',
            }
            and len(self.runtime_children(node)) == 1
        ):
            children = self.runtime_children(node)
            self.mark(node)
            return self.expression(children[0])
        return self.opaque(node, '暂不支持该表达式')

    def called_target(self, node: AstNode) -> tuple[str, bool]:
        name, resolved, _signature = self.unit.call_target(node)
        if name == '<unknown>':
            return name, resolved
        callee_kinds = {
            'DeclRefExpr',
            'UnresolvedLookupExpr',
            'DependentScopeDeclRefExpr',
            'MemberExpr',
            'CXXDependentScopeMemberExpr',
        }
        current = node
        while True:
            self.mark(current)
            if current.kind in callee_kinds:
                break
            children = self.runtime_children(current)
            callee = next(
                (child for child in children if child.kind in callee_kinds),
                children[0] if len(children) == 1 else None,
            )
            if callee is None:
                break
            current = callee
        return name, resolved

    def dim3_components(
        self,
        node: AstNode,
    ) -> tuple[IRExpression | Opaque, ...]:
        path = self.path_to_kind(node, 'CXXConstructExpr')
        if not path:
            return (self.expression(node),)
        for candidate in path:
            self.mark(candidate)
        construct = path[-1]
        return tuple(self.expression(child) for child in construct.children[:3])

    def path_to_kind(
        self,
        node: AstNode,
        kind: str,
    ) -> tuple[AstNode, ...]:
        if node.kind == kind:
            return (node,)
        for child in node.children:
            child_path = self.path_to_kind(child, kind)
            if child_path:
                return (node, *child_path)
        return ()

    def launch(self, node: AstNode) -> Launch | Opaque:
        if len(node.children) < 2:
            return self.opaque(node, 'CUDA launch 缺少配置节点')
        configuration = node.children[1]
        if configuration.kind != 'CallExpr' or len(configuration.children) < 3:
            return self.opaque(node, '无法识别 CUDA launch 配置')
        kernel, _ = self.called_target(node.children[0])
        if kernel == '<unknown>':
            return self.opaque(node, '无法确定 CUDA Kernel 名称')
        self.called_target(configuration.children[0])
        self.mark(node)
        self.mark(configuration)
        return Launch(
            kernel=kernel,
            grid=self.dim3_components(configuration.children[1]),
            block=self.dim3_components(configuration.children[2]),
            shared_memory=(
                self.expression(configuration.children[3])
                if len(configuration.children) >= 4
                else self.opaque(node, 'CUDA launch 缺少 shared memory 参数')
            ),
            stream=(
                self.expression(configuration.children[4])
                if len(configuration.children) >= 5
                else self.opaque(node, 'CUDA launch 缺少 stream 参数')
            ),
            arguments=tuple(
                self.expression(child) for child in node.children[2:]
            ),
            meta=self.meta(node),
        )

    def statements(self, node: AstNode) -> tuple[IRStatement, ...]:
        if node.kind in self._INTENTIONAL_SKIP_REASONS:
            self.skip_tree(node)
            return ()
        if node.kind == 'CompoundStmt':
            self.mark(node)
            statements = []
            for child in node.children:
                statements.extend(self.statements(child))
            return tuple(statements)
        if node.kind == 'DeclStmt':
            self.mark(node)
            statements = []
            for child in node.children:
                statements.extend(self.statements(child))
            return tuple(statements)
        if node.kind == 'VarDecl':
            self.mark(node)
            target = Variable(
                name=node.name or '<unnamed>',
                value_type=_ir_type(node.type_name),
                meta=self.meta(node),
            )
            value = (
                self.expression(node.children[0])
                if node.children
                else self.opaque(node, '变量没有初始化表达式')
            )
            return (Assign(target, value, self.meta(node)),)
        if node.kind == 'IfStmt' and len(node.children) >= 2:
            self.mark(node)
            condition = self.expression(node.children[0])
            then_body = self.statements(node.children[1])
            else_body = (
                self.statements(node.children[2])
                if len(node.children) >= 3
                else ()
            )
            return (If(condition, then_body, else_body, self.meta(node)),)
        if node.kind == 'ReturnStmt':
            self.mark(node)
            value = self.expression(node.children[0]) if node.children else None
            return (Return(value, self.meta(node)),)
        if node.kind == 'CUDAKernelCallExpr':
            return (self.launch(node),)
        if node.kind == 'WhileStmt':
            self.mark(node)
            condition = (
                self.expression(node.children[0]) if node.children else None
            )
            body = (
                self.statements(node.children[1])
                if len(node.children) > 1
                else ()
            )
            return (Loop('while', condition, body, self.meta(node)),)
        if node.kind == 'DoStmt' and node.children:
            self.mark(node)
            body = self.statements(node.children[0])
            condition = (
                self.expression(node.children[1])
                if len(node.children) > 1
                else None
            )
            return (Loop('do', condition, body, self.meta(node)),)
        if node.kind == 'ForStmt' and node.children:
            self.mark(node)
            body_node = node.children[-1]
            prefix = node.children[:-1]
            condition_index = next(
                (
                    index
                    for index, child in enumerate(prefix)
                    if child.type_name == 'bool'
                ),
                None,
            )
            initialization = []
            updates = []
            for index, child in enumerate(prefix):
                if child.kind == 'Unknown':
                    self.mark(child)
                    continue
                if condition_index is not None and index == condition_index:
                    continue
                if condition_index is None or index < condition_index:
                    if child.kind in {'DeclStmt', 'VarDecl'}:
                        initialization.extend(self.statements(child))
                    else:
                        expression = self.expression(child)
                        initialization.append(
                            ExpressionStatement(expression, self.meta(child))
                        )
                else:
                    updates.append(self.expression(child))
            condition_node = (
                prefix[condition_index] if condition_index is not None else None
            )
            condition = (
                self.expression(condition_node)
                if condition_node is not None
                else None
            )
            return (
                Loop(
                    'for',
                    condition,
                    self.statements(body_node),
                    self.meta(node),
                    tuple(initialization),
                    tuple(updates),
                ),
            )
        if (
            node.kind.endswith('Expr')
            or node.kind.endswith('Operator')
            or node.kind
            in {
                'CXXBindTemporaryExpr',
                'ExprWithCleanups',
                'MaterializeTemporaryExpr',
            }
        ):
            value = self.expression(node)
            return (ExpressionStatement(value, self.meta(node)),)
        return (self.opaque(node, '暂不支持该语句'),)

    def lower(self) -> LoweringResult:
        self.mark(self.function)
        parameters = []
        for child in self.function.children:
            if child.kind != 'ParmVarDecl':
                continue
            self.mark(child)
            parameters.append(
                Variable(
                    name=child.name or '<unnamed>',
                    value_type=_ir_type(child.type_name),
                    meta=self.meta(child),
                )
            )
        body_node = next(
            (
                child
                for child in self.function.children
                if child.kind == 'CompoundStmt'
            ),
            None,
        )
        body = self.statements(body_node) if body_node is not None else ()
        return_type_name = (self.function.type_name or 'void').split('(', 1)[0]
        function = Function(
            name=self.function.name or '<unnamed>',
            parameters=tuple(parameters),
            body=body,
            return_type=_ir_type(return_type_name),
            meta=self.meta(self.function),
        )
        accounted_nodes = self.lowered_nodes | self.opaque_nodes
        for node in self.nodes:
            if id(node) in accounted_nodes:
                continue
            if node.kind in self._INTENTIONAL_SKIP_REASONS:
                self.skipped_nodes.add(id(node))
        accounted_nodes |= self.skipped_nodes
        unaccounted_nodes = {
            id(node) for node in self.nodes if id(node) not in accounted_nodes
        }
        lowered_counts = self.counts_for(self.lowered_nodes)
        opaque_counts = self.counts_for(self.opaque_nodes)
        skipped_counts = self.counts_for(self.skipped_nodes)
        unaccounted_counts = self.counts_for(unaccounted_nodes)
        return LoweringResult(
            function=function,
            ast_kind_counts=dict(sorted(self.kind_counts.items())),
            lowered_ast_kind_counts=lowered_counts,
            opaque_ast_kind_counts=opaque_counts,
            skipped_ast_kind_counts=skipped_counts,
            unaccounted_ast_kind_counts=unaccounted_counts,
            lowered_ast_kinds=tuple(lowered_counts),
            opaque_ast_kinds=tuple(opaque_counts),
            skipped_ast_kinds=tuple(skipped_counts),
            unaccounted_ast_kinds=tuple(unaccounted_counts),
            opaque_reasons=tuple(self.opaque_reasons),
            skipped_reasons=tuple(
                f'{kind}: {self._INTENTIONAL_SKIP_REASONS.get(kind, "属于不执行的声明结构，只记录、不生成 IR")}'
                for kind in skipped_counts
            ),
        )


def lower_ast_function(unit: AstUnit, function: AstNode) -> LoweringResult:
    return _Lowerer(unit, function).lower()


def lower_function(unit: AstUnit, name: str) -> LoweringResult:
    return lower_ast_function(unit, unit.require_function(name))
