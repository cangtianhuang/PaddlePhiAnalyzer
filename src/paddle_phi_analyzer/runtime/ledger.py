"""Append-only evidence and state-transition persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .artifacts import canonical_json


class LedgerError(ValueError):
    """Raised when an evidence or event cannot be persisted consistently."""


class EvidenceLedger:
    """Persist immutable evidence and append-only transition events."""

    def __init__(self, run_directory: Path) -> None:
        self.run_directory = run_directory

    def write_evidence(self, result):
        result = result.with_evidence_id()
        assert result.evidence_id is not None
        path = self.run_directory / 'evidence' / f'{result.evidence_id}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = result.to_dict()
        text = (
            json.dumps(
                serialized,
                ensure_ascii=False,
                indent=2,
            )
            + '\n'
        )
        try:
            with path.open('x', encoding='utf-8') as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as error:
            if path.read_text(encoding='utf-8') != text:
                raise LedgerError(
                    f'证据编号发生内容冲突：{result.evidence_id}'
                ) from error
        return result

    def append_event(
        self,
        *,
        tool: str,
        from_state,
        to_state,
        evidence_id: str,
        timestamp: str,
    ) -> None:
        event = {
            'schema_version': 1,
            'timestamp': timestamp,
            'tool': tool,
            'from_state': from_state.value if from_state else None,
            'to_state': to_state.value,
            'evidence_id': evidence_id,
        }
        path = self.run_directory / 'events.jsonl'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(canonical_json(event).decode() + '\n')
            stream.flush()
            os.fsync(stream.fileno())
