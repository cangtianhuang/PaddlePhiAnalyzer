"""Capability registry seam used by the Explorer runtime.

The registry is intentionally empty during the hard-cutover phase. Analysis
adapters are added in later migration phases instead of being smuggled through
the deleted linear run stages.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import CapabilityResult


@dataclass(frozen=True)
class CapabilityDescriptor:
    capability_id: str
    version: str
    description: str
    requires: tuple[str, ...] = ()
    consumes: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    failure_modes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            'capability_id': self.capability_id,
            'version': self.version,
            'description': self.description,
            'requires': list(self.requires),
            'consumes': list(self.consumes),
            'produces': list(self.produces),
            'effects': list(self.effects),
            'failure_modes': list(self.failure_modes),
        }


class CapabilityRegistry:
    """Registry implementation; adapters will be registered in phase 3."""

    def __init__(self) -> None:
        self._descriptors: dict[str, CapabilityDescriptor] = {}

    def descriptors(self) -> tuple[CapabilityDescriptor, ...]:
        return tuple(
            self._descriptors[key] for key in sorted(self._descriptors)
        )

    def invoke(
        self,
        capability_id: str,
        input_payload: dict[str, object] | None = None,
    ) -> CapabilityResult:
        del input_payload
        if capability_id not in self._descriptors:
            return CapabilityResult(
                capability_id=capability_id,
                status='blocked',
                diagnostics=(
                    {
                        'code': 'capability-not-registered',
                        'message': (
                            f'capability is not registered yet: {capability_id}'
                        ),
                    },
                ),
            )
        raise NotImplementedError(capability_id)
