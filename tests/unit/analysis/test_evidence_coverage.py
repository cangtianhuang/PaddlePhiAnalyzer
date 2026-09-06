import pytest

from paddle_phi_analyzer.analysis.evidence_coverage import (
    EvidenceProjectionError,
    project_evidence_provenance,
    project_proof_evidence,
    validate_proof_evidence,
)


def test_proof_evidence_projection_is_round_trippable_and_authoritative():
    obligations = [
        {
            'id': 'semantic-complete',
            'status': 'blocked',
            'reason': 'missing semantic fact',
            'evidence': ['semantic-1'],
        }
    ]
    blockers = [
        {
            'code': 'proof-semantic-incomplete',
            'message': 'semantic evidence is incomplete',
        }
    ]
    projection = project_proof_evidence(
        result='unknown',
        obligations=obligations,
        blockers=blockers,
        gap_ids=['gap-1'],
    )
    proof = {
        'result': 'unknown',
        'obligations': obligations,
        'blockers': blockers,
        'evidence': {
            'semantic': {
                'artifact_id': 'semantic-1',
                'sha256': 'a' * 64,
            },
            'contracts': {
                'artifact_id': 'contracts-1',
                'sha256': 'b' * 64,
            },
            'paths': {
                'artifact_id': 'paths-1',
                'sha256': 'c' * 64,
            },
        },
        'evidence_provenance': project_evidence_provenance(
            (
                (
                    'semantic',
                    {'artifact_id': 'semantic-1', 'sha256': 'a' * 64},
                    'semantic-1',
                ),
                (
                    'contracts',
                    {'artifact_id': 'contracts-1', 'sha256': 'b' * 64},
                    'contracts-1',
                ),
                (
                    'paths',
                    {'artifact_id': 'paths-1', 'sha256': 'c' * 64},
                    'paths-1',
                ),
            )
        ),
        **projection,
    }

    assert validate_proof_evidence(proof) == {
        **projection,
        'result': 'unknown',
        'obligations': obligations,
        'blockers': blockers,
        'evidence_provenance': proof['evidence_provenance'],
    }

    proof['obligation_coverage'] = {
        **proof['obligation_coverage'],
        'blocked': 0,
    }
    with pytest.raises(EvidenceProjectionError):
        validate_proof_evidence(proof)

    proof['obligation_coverage'] = projection['obligation_coverage']
    proof['evidence_provenance'] = []
    with pytest.raises(EvidenceProjectionError):
        validate_proof_evidence(proof)
