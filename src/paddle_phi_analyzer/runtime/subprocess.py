"""Allowlisted local subprocess capability adapter and canonical draft protocol."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .capability_api import CapabilityContext
from .contracts import (
    ArtifactDraft,
    CapabilityResult,
    ContractError,
    required_string,
)

PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class ProcessResult:
    returncode: int | None
    stdout: str
    stderr: str


class ProcessRunner(Protocol):
    def run(
        self,
        command: tuple[str, ...],
        *,
        stdin: str,
        timeout: float,
        environment: dict[str, str],
        cwd: Path,
    ) -> ProcessResult: ...


class LocalProcessRunner:
    """Real process runner with shell disabled and bounded captured output."""

    def run(
        self,
        command: tuple[str, ...],
        *,
        stdin: str,
        timeout: float,
        environment: dict[str, str],
        cwd: Path,
    ) -> ProcessResult:
        try:
            completed = subprocess.run(
                list(command),
                input=stdin,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                cwd=cwd,
                env=environment,
            )
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout or ''
            stderr = error.stderr or ''
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors='replace')
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors='replace')
            return ProcessResult(None, stdout, stderr or 'process timed out')
        except OSError as error:
            return ProcessResult(None, '', str(error))
        return ProcessResult(
            completed.returncode, completed.stdout, completed.stderr
        )


class LocalSubprocessAdapter:
    """Run one allowlisted child and normalize its untrusted draft envelope."""

    def __init__(
        self,
        capability_id: str,
        executable_id: str,
        command: tuple[str, ...],
        *,
        timeout: float = 30.0,
        max_output_bytes: int = 1024 * 1024,
        runner: ProcessRunner | None = None,
    ) -> None:
        required_string(capability_id, 'capability_id')
        required_string(executable_id, 'executable_id')
        if not command or not all(
            isinstance(item, str) and item for item in command
        ):
            raise ValueError(
                'subprocess command must be a non-empty string tuple'
            )
        if timeout <= 0:
            raise ValueError('subprocess timeout must be positive')
        if max_output_bytes <= 0:
            raise ValueError('subprocess output limit must be positive')
        self.capability_id = capability_id
        self.executable_id = executable_id
        self.command = command
        self.timeout = timeout
        self.max_output_bytes = max_output_bytes
        self.runner = runner or LocalProcessRunner()

    @classmethod
    def from_allowlist(
        cls,
        capability_id: str,
        executable_id: str,
        allowlist: dict[str, tuple[str, ...]],
        *,
        timeout: float = 30.0,
        max_output_bytes: int = 1024 * 1024,
        runner: ProcessRunner | None = None,
    ) -> LocalSubprocessAdapter:
        """Construct an adapter only after resolving an allowlisted command."""
        return cls(
            capability_id,
            executable_id,
            allowlisted_command(allowlist, executable_id),
            timeout=timeout,
            max_output_bytes=max_output_bytes,
            runner=runner,
        )

    def _canonical_request(self, context: CapabilityContext) -> str:
        return json.dumps(
            {
                'protocol_version': PROTOCOL_VERSION,
                'capability_id': self.capability_id,
                'parameters': context.input_payload,
                'inputs': [
                    {'name': name, 'artifact_ids': list(ids)}
                    for name, ids in context.input_bindings
                ],
                'session': {
                    'session_id': context.session.session_id,
                    'target_id': context.session.identity.target_id,
                    'environment_id': context.session.identity.environment_id,
                },
            },
            ensure_ascii=False,
            separators=(',', ':'),
            sort_keys=True,
        )

    def __call__(self, context: CapabilityContext) -> CapabilityResult:
        try:
            request = self._canonical_request(context)
        except (TypeError, ValueError) as error:
            return CapabilityResult(
                capability_id=self.capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'subprocess-request-invalid',
                        'message': str(error),
                    },
                ),
            )
        environment = {
            'PATH': os.environ.get('PATH', ''),
            'PADDLE_PHI_ENVIRONMENT': context.session.identity.environment_id,
        }
        try:
            result = self.runner.run(
                self.command,
                stdin=request,
                timeout=self.timeout,
                environment=environment,
                cwd=context.project_root,
            )
        except Exception as error:
            return CapabilityResult(
                capability_id=self.capability_id,
                status='recoverable',
                retryable=True,
                diagnostics=(
                    {
                        'code': 'subprocess-runner-failed',
                        'message': f'{type(error).__name__}: {error}',
                    },
                ),
            )
        output = result.stdout
        if (
            len(output.encode('utf-8')) + len(result.stderr.encode('utf-8'))
            > self.max_output_bytes
        ):
            return CapabilityResult(
                capability_id=self.capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'subprocess-output-limit',
                        'message': 'subprocess output exceeded configured limit',
                    },
                ),
            )
        if result.returncode is None:
            return CapabilityResult(
                capability_id=self.capability_id,
                status='recoverable',
                retryable=True,
                diagnostics=(
                    {
                        'code': 'subprocess-timeout',
                        'message': result.stderr or 'subprocess did not finish',
                    },
                ),
            )
        if result.returncode != 0:
            return CapabilityResult(
                capability_id=self.capability_id,
                status='recoverable',
                retryable=True,
                diagnostics=(
                    {
                        'code': 'subprocess-failed',
                        'message': result.stderr
                        or f'exit code {result.returncode}',
                    },
                ),
            )
        try:
            envelope = json.loads(output)
            if (
                json.dumps(
                    envelope,
                    ensure_ascii=False,
                    separators=(',', ':'),
                    sort_keys=True,
                )
                != output.strip()
            ):
                raise ContractError('subprocess output is not canonical JSON')
            if not isinstance(envelope, dict):
                raise ContractError('subprocess output must be an object')
            if envelope.get('protocol_version') != PROTOCOL_VERSION:
                raise ContractError('unsupported subprocess protocol version')
            if envelope.get('capability_id') not in {None, self.capability_id}:
                raise ContractError('subprocess capability_id does not match')
            status = envelope.get('status')
            if status not in {
                'ok',
                'incomplete',
                'blocked',
                'recoverable',
                'invalidated',
                'integrity_error',
            }:
                raise ContractError('subprocess result status is invalid')
            raw_drafts = envelope.get('artifacts', [])
            if not isinstance(raw_drafts, list):
                raise ContractError('subprocess artifacts must be an array')
            drafts = tuple(ArtifactDraft.from_dict(item) for item in raw_drafts)
            diagnostics = envelope.get('diagnostics', [])
            if not isinstance(diagnostics, list) or not all(
                isinstance(item, dict) for item in diagnostics
            ):
                raise ContractError('subprocess diagnostics must be objects')
            retryable = envelope.get('retryable', False)
            if not isinstance(retryable, bool):
                raise ContractError('subprocess retryable must be boolean')
        except (
            ContractError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as error:
            return CapabilityResult(
                capability_id=self.capability_id,
                status='recoverable',
                retryable=False,
                diagnostics=(
                    {
                        'code': 'subprocess-draft-invalid',
                        'message': str(error),
                    },
                ),
            )
        return CapabilityResult(
            capability_id=self.capability_id,
            status=status,
            drafts=drafts,
            diagnostics=tuple(diagnostics),
            retryable=retryable,
        )


def allowlisted_command(
    allowlist: dict[str, tuple[str, ...]], executable_id: str
) -> tuple[str, ...]:
    command = allowlist.get(executable_id)
    if command is None:
        raise ValueError(f'executable is not allowlisted: {executable_id}')
    return command
