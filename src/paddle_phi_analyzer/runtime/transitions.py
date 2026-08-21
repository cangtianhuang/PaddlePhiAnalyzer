"""Validation of append-only run-state transitions."""

from __future__ import annotations

from typing import Any

from .state import RunState


class TransitionError(ValueError):
    """Raised when an event does not follow the run-state graph."""


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise TransitionError(f'{field} 必须是非空字符串')
    return value


def validate_event_transition(
    event: dict[str, Any],
    *,
    current_state: RunState | None,
    index: int,
) -> RunState:
    """Validate one event and return its resulting state."""
    _required_string(event.get('timestamp'), '事件 timestamp')
    tool = _required_string(event.get('tool'), '事件 tool')
    from_value = event.get('from_state')
    try:
        from_state = RunState(from_value) if from_value is not None else None
        to_state = RunState(event.get('to_state'))
    except (TypeError, ValueError) as error:
        raise TransitionError('事件包含未知状态') from error
    if from_state != current_state:
        raise TransitionError('事件状态链不连续')
    if index == 0:
        if tool != 'run-create' or to_state != RunState.CREATED:
            raise TransitionError('首个事件必须创建运行')
    elif tool == 'run-target-check':
        expected = (
            current_state
            if current_state
            in {
                RunState.BUILD_READY,
                RunState.SOURCE_READY,
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_SOURCES_READY,
            }
            else RunState.TARGET_VERIFIED
        )
        if to_state != expected:
            raise TransitionError('目标复查不能改变已完成的后续状态')
    elif tool == 'run-build-prepare':
        if current_state not in {
            RunState.TARGET_VERIFIED,
            RunState.BUILD_READY,
            RunState.SOURCE_READY,
            RunState.INPUT_MODEL_READY,
            RunState.DEPENDENCIES_LISTED,
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
        } or to_state != (
            current_state
            if current_state
            in {
                RunState.SOURCE_READY,
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
                RunState.MODEL_CALLS_SELECTED,
                RunState.MODEL_CALL_SOURCES_READY,
            }
            else RunState.BUILD_READY
        ):
            raise TransitionError('事件包含不允许的 build 状态转换')
    elif tool == 'run-source-read':
        if current_state not in {
            RunState.BUILD_READY,
            RunState.SOURCE_READY,
            RunState.INPUT_MODEL_READY,
            RunState.DEPENDENCIES_LISTED,
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
        } or to_state != (
            current_state
            if current_state
            in {
                RunState.INPUT_MODEL_READY,
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
            }
            else RunState.SOURCE_READY
        ):
            raise TransitionError('事件包含不允许的 source 状态转换')
    elif tool == 'run-input-describe':
        if current_state not in {
            RunState.SOURCE_READY,
            RunState.INPUT_MODEL_READY,
            RunState.DEPENDENCIES_LISTED,
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
        } or to_state != (
            current_state
            if current_state
            in {
                RunState.DEPENDENCIES_LISTED,
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
            }
            else RunState.INPUT_MODEL_READY
        ):
            raise TransitionError('事件包含不允许的 input 状态转换')
    elif tool == 'run-dependency-list':
        allowed = {
            RunState.INPUT_MODEL_READY: {RunState.DEPENDENCIES_LISTED},
            RunState.DEPENDENCIES_LISTED: {RunState.DEPENDENCIES_LISTED},
            RunState.DEPENDENCIES_SELECTED: {RunState.DEPENDENCIES_SELECTED},
            RunState.DEPENDENCY_SOURCES_READY: {
                RunState.DEPENDENCY_SOURCES_READY
            },
            RunState.DEPENDENCY_MODELS_READY: {
                RunState.DEPENDENCY_MODELS_READY
            },
        }
        if to_state not in allowed.get(current_state, set()):
            raise TransitionError('事件包含不允许的 dependency 状态转换')
    elif tool == 'run-dependency-select':
        if current_state not in {
            RunState.DEPENDENCIES_LISTED,
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
        } or to_state not in (
            {current_state}
            if current_state
            in {
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
            }
            else {
                RunState.DEPENDENCIES_SELECTED,
                RunState.DEPENDENCY_SOURCES_READY,
                RunState.DEPENDENCY_MODELS_READY,
            }
        ):
            raise TransitionError('事件包含不允许的 selection 状态转换')
    elif tool == 'run-dependency-source-read':
        if current_state not in {
            RunState.DEPENDENCIES_SELECTED,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
        } or to_state not in {
            current_state,
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
        }:
            raise TransitionError('事件包含不允许的 dependency source 状态转换')
    elif tool == 'run-dependency-model':
        if current_state not in {
            RunState.DEPENDENCY_SOURCES_READY,
            RunState.DEPENDENCY_MODELS_READY,
        } or to_state not in {
            current_state,
            RunState.DEPENDENCY_MODELS_READY,
        }:
            raise TransitionError('事件包含不允许的 dependency model 状态转换')
    elif tool == 'run-model-call-list':
        if (
            current_state
            not in {
                RunState.DEPENDENCY_MODELS_READY,
                RunState.MODEL_CALLS_LISTED,
            }
            or to_state != RunState.MODEL_CALLS_LISTED
        ):
            raise TransitionError('事件包含不允许的 model call list 状态转换')
    elif tool == 'run-model-call-select':
        if current_state not in {
            RunState.MODEL_CALLS_LISTED,
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_MODELS_READY,
        } or to_state not in {
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_MODELS_READY,
        }:
            raise TransitionError(
                '事件包含不允许的 model call selection 状态转换'
            )
    elif tool == 'run-model-call-source-read':
        if current_state not in {
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
        } or to_state not in {
            RunState.MODEL_CALLS_SELECTED,
            RunState.MODEL_CALL_SOURCES_READY,
        }:
            raise TransitionError('事件包含不允许的 model call source 状态转换')
    elif tool == 'run-model-call-model':
        if current_state not in {
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
        } or to_state not in {
            RunState.MODEL_CALL_SOURCES_READY,
            RunState.MODEL_CALL_MODELS_READY,
        }:
            raise TransitionError('事件包含不允许的 model call model 状态转换')
    elif tool == 'run-boundary-compose':
        if (
            current_state != RunState.MODEL_CALL_MODELS_READY
            or to_state != RunState.IR_READY
        ):
            raise TransitionError('事件包含不允许的 boundary 状态转换')
    elif tool == 'run-boundary-condition-build':
        if (
            current_state != RunState.IR_READY
            or to_state != RunState.BOUNDARY_CONDITIONS_READY
        ):
            raise TransitionError(
                '事件包含不允许的 boundary condition 状态转换'
            )
    elif tool == 'run-path-check':
        if (
            current_state != RunState.BOUNDARY_CONDITIONS_READY
            or to_state != RunState.PATHS_CHECKED
        ):
            raise TransitionError('事件包含不允许的 path 状态转换')
    elif tool == 'run-classify':
        if (
            current_state != RunState.PATHS_CHECKED
            or to_state != RunState.CLASSIFIED
        ):
            raise TransitionError('事件包含不允许的 classification 状态转换')
    elif tool == 'run-report-build':
        if (
            current_state != RunState.CLASSIFIED
            or to_state != RunState.REPORTED
        ):
            raise TransitionError('事件包含不允许的 report 状态转换')
    else:
        raise TransitionError('事件包含当前状态机不允许的工具')
    return to_state
