from paddle_phi_analyzer.modeling.ir import (
    Assign,
    Binary,
    ExpressionStatement,
    IntegerLiteral,
    Loop,
    MachineIntegerType,
    NodeMeta,
    SourceRef,
    Unary,
    Variable,
)
from paddle_phi_analyzer.modeling.loop_summaries import summarize_loop


def _meta() -> NodeMeta:
    return NodeMeta(SourceRef('/project/kernel.cu', 8, 3), 'int')


def _summary(expression):
    return {'kind': type(expression).__name__}


def _for_loop(start: int, bound: int, step: str = '++') -> Loop:
    meta = _meta()
    integer = MachineIntegerType(8, True)
    variable = Variable('index', integer, meta)
    return Loop(
        'for',
        Binary(
            '<' if step == '++' else '>=',
            variable,
            IntegerLiteral(bound, integer, meta),
            integer,
            meta,
        ),
        (),
        meta,
        (Assign(variable, IntegerLiteral(start, integer, meta), meta),),
        (Unary(step, variable, integer, meta),),
    )


def test_canonical_for_loop_has_finite_bound_and_progress_invariant():
    record = summarize_loop(
        _for_loop(0, 4), expression_summary=_summary, location=None
    )

    assert record['iteration_bound'] == {
        'status': 'observed',
        'minimum': 0,
        'maximum': 4,
        'reason': None,
    }
    assert record['induction']['status'] == 'observed'
    assert record['induction']['variable'] == 'index'
    assert record['invariants'][0]['status'] == 'observed'


def test_dynamic_loop_bound_stays_unknown():
    meta = _meta()
    integer = MachineIntegerType(32, True)
    index = Variable('index', integer, meta)
    limit = Variable('limit', integer, meta)
    loop = Loop(
        'while',
        Binary('<', index, limit, integer, meta),
        (ExpressionStatement(Unary('++', index, integer, meta), meta),),
        meta,
    )

    record = summarize_loop(loop, expression_summary=_summary, location=None)

    assert record['iteration_bound']['status'] == 'unknown'
    assert record['invariants'][0]['status'] == 'unknown'
    assert record['iteration_bound']['maximum'] is None


def test_loop_terminal_step_must_fit_machine_integer_domain():
    record = summarize_loop(
        _for_loop(126, 128), expression_summary=_summary, location=None
    )

    assert record['iteration_bound']['status'] == 'unknown'
    assert '机器整数域' in record['iteration_bound']['reason']
