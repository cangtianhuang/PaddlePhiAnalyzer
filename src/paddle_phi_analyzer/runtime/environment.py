"""Compatibility exports for the workspace environment service."""

from ..frontend.environment import (
    EnvironmentError,
    WorkspaceEnvironment,
    WorkspaceEnvironmentLock,
    load_environment_lock,
    resolve_workspace_environment,
)

__all__ = [
    'EnvironmentError',
    'WorkspaceEnvironment',
    'WorkspaceEnvironmentLock',
    'load_environment_lock',
    'resolve_workspace_environment',
]
