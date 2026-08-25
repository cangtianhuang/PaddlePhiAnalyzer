"""Small runtime primitives shared by capability domain adapters."""

from __future__ import annotations

from .capability_api import CapabilityContext, CapabilityInputError
from .capability_contracts import AdapterResult
from .contract_primitives import content_id
from .evidence_contracts import (
    Claim,
    Gap,
    RecoveryCapability,
    RecoveryObligation,
)


def load_payload(
    context: CapabilityContext, artifact_id: str
) -> dict[str, object]:
    loaded = context.artifacts.load(artifact_id)
    value = loaded['payload']
    if not isinstance(value, dict):
        raise ValueError(f'artifact payload must be an object: {artifact_id}')
    return value


def require_artifact_binding(
    record: dict[str, object], field: str, artifact_id: str
) -> None:
    reference = record.get(field)
    if (
        not isinstance(reference, dict)
        or reference.get('artifact_id') != artifact_id
    ):
        raise CapabilityInputError(
            f'{field} artifact binding does not match {artifact_id}'
        )


def gap(
    *,
    capability_id: str,
    code: str,
    statement: str,
    identity: object | None = None,
    evidence: tuple[str, ...] = (),
    severity: str = 'blocking',
    required_for: tuple[str, ...] = (),
    recovery_obligations: tuple[RecoveryObligation, ...] = (),
) -> Gap:
    # Upstream records can legitimately share a code and message.  Include
    # their stable identity in the graph-node hash without exposing it in the
    # persisted gap schema.
    identity_payload = {
        'capability_id': capability_id,
        'code': code,
        'statement': statement,
        'evidence': list(evidence),
        'required_for': list(required_for),
        'recovery_obligations': [
            item.to_dict() for item in recovery_obligations
        ],
    }
    if identity is not None:
        identity_payload['upstream_identity'] = identity
    return Gap(
        gap_id=content_id(
            'gap',
            identity_payload,
        ),
        code=code,
        severity=severity,
        statement=statement,
        required_for=required_for,
        evidence=evidence,
        recovery_obligations=recovery_obligations,
    )


def claim(
    *,
    capability_id: str,
    statement: str,
    evidence: tuple[str, ...],
    authority: str = 'observed',
) -> Claim:
    return Claim(
        claim_id=content_id(
            'claim',
            {
                'capability_id': capability_id,
                'statement': statement,
                'evidence': list(evidence),
            },
        ),
        claim_type='observed-artifact',
        disposition='observed',
        statement=statement,
        evidence=evidence,
        authority=authority,
    )


def artifact_reference(
    context: CapabilityContext, artifact_id: str
) -> dict[str, str]:
    ref = context.artifacts.ref(artifact_id)
    return {
        'kind': 'artifact',
        'artifact_id': artifact_id,
        'sha256': ref.content_sha256,
    }


def bound_ids(context: CapabilityContext, name: str) -> tuple[str, ...]:
    return context.artifact_ids(name, required=False)


def string_list(
    value: object, field: str, *, required: bool = True
) -> tuple[str, ...]:
    if value is None and not required:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise CapabilityInputError(f'{field} must be a string array')
    if required and not value:
        raise CapabilityInputError(f'{field} must be a non-empty string array')
    if len(value) != len(set(value)):
        raise CapabilityInputError(f'{field} must not contain duplicates')
    return tuple(value)


def required_object(
    context: CapabilityContext, field: str
) -> dict[str, object]:
    value = context.parameters.get(field)
    if not isinstance(value, dict) or not value:
        raise CapabilityInputError(f'{field} must be a non-empty object')
    return dict(value)


def conflict_recovery() -> RecoveryObligation:
    return RecoveryObligation(
        obligation_id='reconcile-evidence-conflict',
        reason='Reconcile both conflicting observations before selecting a result.',
        required_evidence=('evidence-reconciliation',),
        capability_contracts=(
            RecoveryCapability(
                capability_id='evidence.reconcile',
                input_evidence=('evidence-conflict',),
                output_evidence=('evidence-reconciliation',),
            ),
        ),
        prohibited_assumptions=(
            'Do not select either conflict source without an immutable reconciliation.',
        ),
    )


def dependency_recovery(target: str) -> RecoveryObligation:
    """Describe the generic evidence needed to close one dependency gap."""
    return RecoveryObligation(
        obligation_id=content_id('recovery', {'dependency_target': target}),
        reason=(
            f'Resolve dependency target {target!r} with scoped source evidence '
            'or a deterministic external contract.'
        ),
        required_evidence=('function-model-or-external-contract',),
        capability_contracts=(
            RecoveryCapability(
                capability_id='scope.expand',
                input_evidence=('dependency-gap',),
                output_evidence=('source-scope',),
            ),
            RecoveryCapability(
                capability_id='frontend.ast-build',
                input_evidence=('source-scope',),
                output_evidence=('ast-artifact',),
            ),
            RecoveryCapability(
                capability_id='modeling.function-model',
                input_evidence=('ast-artifact',),
                output_evidence=('function-model',),
            ),
            RecoveryCapability(
                capability_id='evidence.external-contract',
                input_evidence=('ast-artifact',),
                output_evidence=('external-contract',),
            ),
        ),
        prohibited_assumptions=(
            'Do not infer a dependency contract from its call name or blocker text alone.',
            'Do not use agent_assertion as closure evidence.',
        ),
    )


def proof_recovery(code: str) -> RecoveryObligation:
    """Return a candidate evidence contract for one proof blocker."""
    capability = {
        'proof-semantic-incomplete': (
            'modeling.semantic-lower',
            ('ast-artifact',),
            ('semantic-model',),
        ),
        'proof-artifact-binding-incomplete': (
            'modeling.semantic-lower',
            ('ast-artifact',),
            ('semantic-model',),
        ),
        'proof-boundary-contracts-incomplete': (
            'analysis.boundary-contracts',
            ('semantic-model',),
            ('boundary-contracts',),
        ),
        'proof-path-coverage-incomplete': (
            'analysis.symbolic-paths',
            ('boundary-contracts',),
            ('symbolic-paths',),
        ),
        'proof-control-flow-uncovered': (
            'analysis.symbolic-paths',
            ('boundary-contracts',),
            ('symbolic-paths',),
        ),
    }.get(code)
    capability_contracts = ()
    required_evidence = ('additional-evidence',)
    if capability is not None:
        capability_id, input_evidence, output_evidence = capability
        capability_contracts = (
            RecoveryCapability(
                capability_id=capability_id,
                input_evidence=input_evidence,
                output_evidence=output_evidence,
            ),
        )
        required_evidence = output_evidence
    return RecoveryObligation(
        obligation_id=content_id('recovery', {'blocker_code': code}),
        reason=f'Provide evidence that closes proof blocker {code}.',
        required_evidence=required_evidence,
        capability_contracts=capability_contracts,
        prohibited_assumptions=(
            'Do not infer the missing proof fact from the blocker message alone.',
        ),
    )


__all__ = [
    'AdapterResult',
    'artifact_reference',
    'bound_ids',
    'claim',
    'conflict_recovery',
    'dependency_recovery',
    'gap',
    'load_payload',
    'proof_recovery',
    'require_artifact_binding',
    'required_object',
    'string_list',
]
