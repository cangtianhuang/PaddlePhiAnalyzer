"""Authoritative run states and the externally visible next-tool graph."""

from enum import Enum


class RunState(str, Enum):
    CREATED = 'CREATED'
    TARGET_VERIFIED = 'TARGET_VERIFIED'
    BUILD_READY = 'BUILD_READY'
    SOURCE_READY = 'SOURCE_READY'
    INPUT_MODEL_READY = 'INPUT_MODEL_READY'
    DEPENDENCIES_LISTED = 'DEPENDENCIES_LISTED'
    DEPENDENCIES_SELECTED = 'DEPENDENCIES_SELECTED'
    DEPENDENCY_SOURCES_READY = 'DEPENDENCY_SOURCES_READY'
    DEPENDENCY_MODELS_READY = 'DEPENDENCY_MODELS_READY'
    MODEL_CALLS_LISTED = 'MODEL_CALLS_LISTED'
    MODEL_CALLS_SELECTED = 'MODEL_CALLS_SELECTED'
    MODEL_CALL_SOURCES_READY = 'MODEL_CALL_SOURCES_READY'
    MODEL_CALL_MODELS_READY = 'MODEL_CALL_MODELS_READY'
    IR_READY = 'IR_READY'
    BOUNDARY_CONDITIONS_READY = 'BOUNDARY_CONDITIONS_READY'
    PATHS_CHECKED = 'PATHS_CHECKED'
    CLASSIFIED = 'CLASSIFIED'
    REPORTED = 'REPORTED'


_NEXT_TOOLS: dict[RunState, tuple[str, ...]] = {
    RunState.CREATED: ('run-target-check',),
    RunState.TARGET_VERIFIED: ('run-target-check', 'run-build-prepare'),
    RunState.BUILD_READY: (
        'run-target-check',
        'run-build-prepare',
        'run-source-read',
    ),
    RunState.SOURCE_READY: (
        'run-target-check',
        'run-build-prepare',
        'run-source-read',
        'run-input-describe',
    ),
    RunState.INPUT_MODEL_READY: (
        'run-target-check',
        'run-build-prepare',
        'run-source-read',
        'run-input-describe',
        'run-dependency-list',
    ),
    RunState.DEPENDENCIES_LISTED: (
        'run-target-check',
        'run-build-prepare',
        'run-source-read',
        'run-input-describe',
        'run-dependency-list',
        'run-dependency-select',
    ),
    RunState.DEPENDENCIES_SELECTED: (
        'run-target-check',
        'run-build-prepare',
        'run-source-read',
        'run-input-describe',
        'run-dependency-list',
        'run-dependency-select',
        'run-dependency-source-read',
    ),
    RunState.DEPENDENCY_SOURCES_READY: (
        'run-target-check',
        'run-build-prepare',
        'run-source-read',
        'run-input-describe',
        'run-dependency-list',
        'run-dependency-select',
        'run-dependency-source-read',
        'run-dependency-model',
    ),
    RunState.DEPENDENCY_MODELS_READY: ('run-model-call-list',),
    RunState.MODEL_CALLS_LISTED: (
        'run-model-call-list',
        'run-model-call-select',
    ),
    RunState.MODEL_CALLS_SELECTED: ('run-model-call-source-read',),
    RunState.MODEL_CALL_SOURCES_READY: ('run-model-call-model',),
    RunState.MODEL_CALL_MODELS_READY: ('run-boundary-compose',),
    RunState.IR_READY: ('run-boundary-condition-build',),
    RunState.BOUNDARY_CONDITIONS_READY: ('run-path-check',),
    RunState.PATHS_CHECKED: ('run-classify',),
    RunState.CLASSIFIED: ('run-report-build',),
    RunState.REPORTED: (),
}


def next_allowed_tools(state: RunState) -> tuple[str, ...]:
    """Return the tools that may be called for a verified run state."""
    return _NEXT_TOOLS.get(state, ())
