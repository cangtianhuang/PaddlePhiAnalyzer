"""Read-only inspection of evidence already committed to one session."""

from __future__ import annotations

from dataclasses import dataclass

from .artifact_contracts import ArtifactRef
from .capability_api import CapabilityContext, CapabilityInputError
from .capability_contracts import AdapterResult
from .evidence_contracts import Claim, Event, Gap


@dataclass(frozen=True)
class EvidenceSnapshot:
    """The committed graph projection exposed to read-only capabilities."""

    session_id: str
    artifacts: tuple[ArtifactRef, ...]
    claims: tuple[Claim, ...]
    gaps: tuple[Gap, ...]
    events: tuple[Event, ...]
    artifact_events: tuple[tuple[str, tuple[str, ...]], ...]

    def artifact_event_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.artifact_events)

    def artifact_map(self) -> dict[str, ArtifactRef]:
        return {item.artifact_id: item for item in self.artifacts}

    def event_map(self) -> dict[str, Event]:
        return {item.event_id: item for item in self.events}


def _text(payload: dict[str, object], name: str) -> str | None:
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise CapabilityInputError(f'{name} must be a non-empty string')
    return value


def _location(payload: dict[str, object]) -> dict[str, object] | None:
    values = [payload.get('location'), payload.get('source_location')]
    values = [item for item in values if item is not None]
    if len(values) > 1 and values[0] != values[1]:
        raise CapabilityInputError(
            'location and source_location must describe the same location'
        )
    if not values:
        return None
    value = values[0]
    if not isinstance(value, dict) or not value:
        raise CapabilityInputError('source location must be a non-empty object')
    allowed = {'path', 'file', 'line', 'column'}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise CapabilityInputError(
            'source location contains unknown fields: ' + ', '.join(unknown)
        )
    if 'path' not in value and 'file' not in value:
        raise CapabilityInputError('source location needs path or file')
    if 'path' in value and 'file' in value and value['path'] != value['file']:
        raise CapabilityInputError('source location path and file differ')
    path = value.get('path', value.get('file'))
    if not isinstance(path, str) or not path:
        raise CapabilityInputError('source location path must be non-empty')
    result: dict[str, object] = {'path': path}
    for field in ('line', 'column'):
        if field in value:
            number = value[field]
            if (
                isinstance(number, bool)
                or not isinstance(number, int)
                or number <= 0
            ):
                raise CapabilityInputError(
                    f'source location {field} must be a positive integer'
                )
            result[field] = number
    return result


def _location_matches(value: object, expected: dict[str, object]) -> bool:
    if isinstance(value, dict):
        path = value.get('path', value.get('file'))
        if path == expected.get('path') and all(
            value.get(field) == expected[field]
            for field in expected
            if field != 'path'
        ):
            return True
        return any(_location_matches(item, expected) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_location_matches(item, expected) for item in value)
    return False


def _artifact_location(
    context: CapabilityContext,
    ref: ArtifactRef,
    expected: dict[str, object] | None,
) -> bool:
    if expected is None:
        return True
    payload = context.artifacts.load(ref.artifact_id)['payload']
    return _location_matches(payload, expected)


def _ancestors(artifact_id: str, artifacts: dict[str, ArtifactRef]) -> set[str]:
    result: set[str] = {artifact_id} if artifact_id in artifacts else set()
    ref = artifacts.get(artifact_id)
    pending = list(ref.inputs) if ref is not None else []
    while pending:
        current = pending.pop()
        if current in result:
            continue
        result.add(current)
        ref = artifacts.get(current)
        if ref is not None:
            pending.extend(ref.inputs)
    return result


def _observation(
    kind: str, identifier: str, value: object, **extra: object
) -> dict[str, object]:
    return {'kind': kind, 'id': identifier, kind: value, **extra}


def inspect_evidence(context: CapabilityContext) -> AdapterResult:
    """Filter only graph nodes and artifacts proven to belong to this session."""

    capability_id = 'evidence.inspect'
    evidence = context.evidence
    if evidence is None:
        raise CapabilityInputError('committed evidence snapshot is unavailable')
    allowed_fields = {
        'artifact',
        'artifact_id',
        'artifact_kind',
        'event_id',
        'gap_code',
        'lineage_input',
        'input_ref',
        'limit',
        'location',
        'source_location',
    }
    unknown = sorted(set(context.parameters) - allowed_fields)
    if unknown:
        raise CapabilityInputError(
            'evidence query contains unknown fields: ' + ', '.join(unknown)
        )
    artifact_id = _text(context.parameters, 'artifact_id')
    parameter_artifact = _text(context.parameters, 'artifact')
    if (
        artifact_id is not None
        and parameter_artifact is not None
        and artifact_id != parameter_artifact
    ):
        raise CapabilityInputError('artifact and artifact_id differ')
    artifact_id = artifact_id or parameter_artifact
    bound = dict(context.artifact_bindings).get('artifact', ())
    if bound:
        if artifact_id is not None and artifact_id != bound[0]:
            raise CapabilityInputError(
                'artifact_id differs from artifact input binding'
            )
        artifact_id = bound[0]
    lineage_input = _text(context.parameters, 'lineage_input')
    input_ref = _text(context.parameters, 'input_ref')
    if (
        lineage_input is not None
        and input_ref is not None
        and lineage_input != input_ref
    ):
        raise CapabilityInputError('lineage_input and input_ref differ')
    lineage_input = lineage_input or input_ref
    location = _location(context.parameters)
    artifact_kind = _text(context.parameters, 'artifact_kind')
    gap_code = _text(context.parameters, 'gap_code')
    event_id = _text(context.parameters, 'event_id')
    limit = context.integer('limit', default=256)
    if limit > 512:
        raise CapabilityInputError('limit must not exceed 512')

    artifact_map = evidence.artifact_map()
    event_map = evidence.event_map()
    authorized_artifacts = set(artifact_map)
    if artifact_id is not None and artifact_id not in authorized_artifacts:
        return AdapterResult(
            capability_id=capability_id,
            status='blocked',
            diagnostics=(
                {
                    'code': 'evidence-artifact-unauthorized',
                    'message': artifact_id,
                },
            ),
        )
    if lineage_input is not None and lineage_input not in authorized_artifacts:
        return AdapterResult(
            capability_id=capability_id,
            status='blocked',
            diagnostics=(
                {
                    'code': 'evidence-artifact-unauthorized',
                    'message': lineage_input,
                },
            ),
        )
    if event_id is not None and event_id not in event_map:
        return AdapterResult(
            capability_id=capability_id,
            status='blocked',
            diagnostics=(
                {'code': 'evidence-event-unauthorized', 'message': event_id},
            ),
        )

    artifact_events = evidence.artifact_event_map()
    observations: list[dict[str, object]] = []
    artifact_filter_active = any(
        item is not None for item in (artifact_id, artifact_kind, lineage_input)
    )
    event_filter_active = event_id is not None
    gap_filter_active = gap_code is not None

    if (
        artifact_filter_active
        or not gap_filter_active
        and not event_filter_active
    ):
        for ref in evidence.artifacts:
            if artifact_id is not None and ref.artifact_id != artifact_id:
                continue
            if artifact_kind is not None and ref.kind != artifact_kind:
                continue
            if lineage_input is not None and lineage_input not in _ancestors(
                ref.artifact_id, artifact_map
            ):
                continue
            if event_id is not None and event_id not in artifact_events.get(
                ref.artifact_id, ()
            ):
                continue
            if not _artifact_location(context, ref, location):
                continue
            observations.append(
                _observation(
                    'artifact',
                    ref.artifact_id,
                    ref.to_dict(),
                    artifact_id=ref.artifact_id,
                    event_ids=list(artifact_events.get(ref.artifact_id, ())),
                )
            )

    if (
        not artifact_filter_active
        and not gap_filter_active
        and not event_filter_active
    ):
        for claim in evidence.claims:
            if location is not None and not _location_matches(
                claim.locations, location
            ):
                continue
            observations.append(
                _observation(
                    'claim',
                    claim.claim_id,
                    claim.to_dict(),
                    claim_id=claim.claim_id,
                )
            )
        for gap in evidence.gaps:
            if gap_code is not None and gap.code != gap_code:
                continue
            if location is not None:
                matching = any(
                    evidence_artifact in artifact_map
                    and _artifact_location(
                        context, artifact_map[evidence_artifact], location
                    )
                    for evidence_artifact in gap.evidence
                )
                if not matching:
                    continue
            observations.append(
                _observation(
                    'gap', gap.gap_id, gap.to_dict(), gap_id=gap.gap_id
                )
            )
    elif gap_filter_active and not event_filter_active:
        for gap in evidence.gaps:
            if gap.code != gap_code:
                continue
            if artifact_id is not None and artifact_id not in gap.evidence:
                continue
            if location is not None:
                matching = any(
                    evidence_artifact in artifact_map
                    and _artifact_location(
                        context, artifact_map[evidence_artifact], location
                    )
                    for evidence_artifact in gap.evidence
                )
                if not matching:
                    continue
            observations.append(
                _observation(
                    'gap', gap.gap_id, gap.to_dict(), gap_id=gap.gap_id
                )
            )

    if event_id is not None:
        event = event_map[event_id]
        if location is None or _location_matches(event.decision, location):
            observations.append(
                _observation(
                    'event',
                    event.event_id,
                    event.to_dict(),
                    event_id=event.event_id,
                )
            )
    elif not artifact_filter_active and not gap_filter_active:
        for event in evidence.events:
            observations.append(
                _observation(
                    'event',
                    event.event_id,
                    event.to_dict(),
                    event_id=event.event_id,
                )
            )

    observations.sort(key=lambda item: (str(item['kind']), str(item['id'])))
    observations = observations[:limit]
    diagnostics: tuple[dict[str, object], ...] = ()
    if not observations:
        diagnostics = (
            {
                'code': 'evidence-query-empty',
                'message': 'no committed evidence matched the query',
            },
        )
    return AdapterResult(
        capability_id=capability_id,
        status='ok',
        observations=tuple(observations),
        diagnostics=diagnostics,
    )
