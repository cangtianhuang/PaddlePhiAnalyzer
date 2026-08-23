import json
import subprocess
from pathlib import Path

from paddle_phi_analyzer.runtime.artifacts import ArtifactStore
from paddle_phi_analyzer.runtime.capability_api import CapabilityContext
from paddle_phi_analyzer.runtime.contracts import CapabilityResult
from paddle_phi_analyzer.runtime.session import SessionStore
from paddle_phi_analyzer.runtime.subprocess import (
    LocalProcessRunner,
    LocalSubprocessAdapter,
    ProcessResult,
    allowlisted_command,
)


def _session(root: Path):
    paddle = root / '.workspace' / 'paddle'
    source = paddle / 'paddle' / 'kernel.cu'
    source.parent.mkdir(parents=True)
    source.write_text(
        'PD_REGISTER_KERNEL(fixture, GPU, ALL_LAYOUT, Kernel, float) {}\n',
        encoding='utf-8',
    )
    subprocess.run(['git', '-C', str(paddle), 'init'], check=True)
    subprocess.run(['git', '-C', str(paddle), 'add', '.'], check=True)
    subprocess.run(
        [
            'git',
            '-C',
            str(paddle),
            '-c',
            'user.name=Test',
            '-c',
            'user.email=test@example.com',
            'commit',
            '-m',
            'fixture',
        ],
        check=True,
        capture_output=True,
    )
    commit = subprocess.run(
        ['git', '-C', str(paddle), 'rev-parse', 'HEAD'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    configs = root / 'configs'
    configs.mkdir()
    source_lock = configs / 'source.json'
    source_lock.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'commit': commit,
                'workspace': '.workspace/paddle',
            }
        ),
        encoding='utf-8',
    )
    target = configs / 'target.json'
    target.write_text(
        json.dumps(
            {
                'schema_version': 2,
                'target_id': 'fixture-target',
                'kernel_name': 'fixture',
                'backend': 'GPU',
                'layout': 'ALL_LAYOUT',
                'dtype': 'float',
                'source': 'paddle/kernel.cu',
                'entry': 'Kernel',
            }
        ),
        encoding='utf-8',
    )
    profile = configs / 'profile.json'
    profile.write_text(
        json.dumps(
            {
                'schema_version': 1,
                'profile_id': 'fixture-profile',
                'paddle_commit': commit,
                'manifest': 'environment.json',
                'fingerprint': 'b' * 64,
            }
        ),
        encoding='utf-8',
    )
    store = SessionStore(root)
    return store, store.create(source_lock, target, profile)


class FakeRunner:
    def __init__(self, result: ProcessResult):
        self.result = result
        self.command = None
        self.stdin = None
        self.timeout = None
        self.environment = None
        self.cwd = None

    def run(self, command, *, stdin, timeout, environment, cwd):
        self.command = command
        self.stdin = stdin
        self.timeout = timeout
        self.environment = environment
        self.cwd = cwd
        return self.result


def _context(root: Path, session) -> CapabilityContext:
    return CapabilityContext(
        project_root=root,
        session=session,
        artifacts=ArtifactStore(root),
        input_payload={'value': 'fixture', 'capability_id': 'spoof'},
    )


def _envelope(capability_id: str) -> str:
    return json.dumps(
        {
            'artifacts': [
                {
                    'kind': 'evidence',
                    'output_key': 'one',
                    'payload': {'value': 1},
                    'schema': 'evidence-v1',
                }
            ],
            'capability_id': capability_id,
            'diagnostics': [],
            'protocol_version': 1,
            'retryable': False,
            'status': 'ok',
        },
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    )


def test_subprocess_adapter_sends_canonical_request_and_returns_draft(tmp_path):
    store, session = _session(tmp_path)
    runner = FakeRunner(ProcessResult(0, _envelope('probe.child'), ''))
    adapter = LocalSubprocessAdapter(
        'probe.child',
        'fixture',
        ('fixture-child',),
        runner=runner,
    )

    result = adapter(_context(tmp_path, session))

    assert isinstance(result, CapabilityResult)
    assert result.status == 'ok'
    assert result.drafts[0].output_key == 'one'
    request = json.loads(runner.stdin)
    assert request['capability_id'] == 'probe.child'
    assert request['parameters']['capability_id'] == 'spoof'
    assert runner.command == ('fixture-child',)
    assert runner.environment == {
        'PATH': runner.environment['PATH'],
        'PADDLE_PHI_ENVIRONMENT': session.identity.environment_id,
    }
    assert runner.cwd == tmp_path
    assert store.load(session.session_id) == session


def test_subprocess_adapter_normalizes_process_failures(tmp_path):
    _, session = _session(tmp_path)
    context = _context(tmp_path, session)

    timeout = LocalSubprocessAdapter(
        'probe.timeout',
        'fixture',
        ('fixture-child',),
        runner=FakeRunner(ProcessResult(None, '', 'timed out')),
    )(context)
    assert timeout.status == 'recoverable'
    assert timeout.retryable is True
    assert timeout.diagnostics[0]['code'] == 'subprocess-timeout'

    failed = LocalSubprocessAdapter(
        'probe.failed',
        'fixture',
        ('fixture-child',),
        runner=FakeRunner(ProcessResult(3, '', 'bad input')),
    )(context)
    assert failed.status == 'recoverable'
    assert failed.diagnostics[0]['code'] == 'subprocess-failed'

    oversized = LocalSubprocessAdapter(
        'probe.large',
        'fixture',
        ('fixture-child',),
        max_output_bytes=4,
        runner=FakeRunner(ProcessResult(0, '{}', 'too large')),
    )(context)
    assert oversized.status == 'recoverable'
    assert oversized.diagnostics[0]['code'] == 'subprocess-output-limit'


def test_subprocess_adapter_preserves_blocked_status_without_drafts(tmp_path):
    _, session = _session(tmp_path)
    envelope = json.dumps(
        {
            'artifacts': [],
            'capability_id': 'probe.blocked',
            'diagnostics': [{'code': 'missing-input'}],
            'protocol_version': 1,
            'retryable': False,
            'status': 'blocked',
        },
        separators=(',', ':'),
        sort_keys=True,
    )
    result = LocalSubprocessAdapter(
        'probe.blocked',
        'fixture',
        ('fixture-child',),
        runner=FakeRunner(ProcessResult(0, envelope, '')),
    )(_context(tmp_path, session))
    assert result.status == 'blocked'
    assert result.diagnostics == ({'code': 'missing-input'},)


def test_subprocess_adapter_rejects_noncanonical_and_forged_artifacts(tmp_path):
    _, session = _session(tmp_path)
    context = _context(tmp_path, session)

    noncanonical = LocalSubprocessAdapter(
        'probe.noncanonical',
        'fixture',
        ('fixture-child',),
        runner=FakeRunner(ProcessResult(0, '{"status": "ok"}', '')),
    )(context)
    assert noncanonical.status == 'recoverable'
    assert noncanonical.diagnostics[0]['code'] == 'subprocess-draft-invalid'

    forged = json.dumps(
        {
            'artifacts': [
                {
                    'artifact_id': 'forged',
                    'kind': 'evidence',
                    'output_key': 'one',
                    'payload': {'value': 1},
                    'schema': 'evidence-v1',
                }
            ],
            'capability_id': 'probe.forged',
            'diagnostics': [],
            'protocol_version': 1,
            'retryable': False,
            'status': 'ok',
        },
        separators=(',', ':'),
        sort_keys=True,
    )
    result = LocalSubprocessAdapter(
        'probe.forged',
        'fixture',
        ('fixture-child',),
        runner=FakeRunner(ProcessResult(0, forged, '')),
    )(context)
    assert result.status == 'recoverable'
    assert result.diagnostics[0]['code'] == 'subprocess-draft-invalid'


def test_allowlisted_command_rejects_unknown_executable():
    assert allowlisted_command({'fixture': ('fixture-child',)}, 'fixture') == (
        'fixture-child',
    )
    try:
        allowlisted_command({}, 'missing')
    except ValueError as error:
        assert 'not allowlisted' in str(error)
    else:
        raise AssertionError('unknown executable should be rejected')


def test_subprocess_adapter_from_allowlist_resolves_only_registered_command(
    tmp_path,
):
    _, session = _session(tmp_path)
    runner = FakeRunner(ProcessResult(0, _envelope('probe.allowed'), ''))
    adapter = LocalSubprocessAdapter.from_allowlist(
        'probe.allowed',
        'fixture',
        {'fixture': ('fixture-child', '--protocol', '1')},
        runner=runner,
    )
    assert adapter.command == ('fixture-child', '--protocol', '1')
    assert adapter(_context(tmp_path, session)).status == 'ok'

    try:
        LocalSubprocessAdapter.from_allowlist(
            'probe.missing', 'missing', {}, runner=runner
        )
    except ValueError as error:
        assert 'not allowlisted' in str(error)
    else:
        raise AssertionError('unknown executable should be rejected')


def test_local_process_runner_disables_shell(tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen['command'] = command
        seen.update(kwargs)
        return type(
            'Completed', (), {'returncode': 0, 'stdout': '{}', 'stderr': ''}
        )()

    monkeypatch.setattr(
        'paddle_phi_analyzer.runtime.subprocess.subprocess.run', fake_run
    )
    result = LocalProcessRunner().run(
        ('fixture-child',),
        stdin='{}',
        timeout=2,
        environment={'PATH': '/bin'},
        cwd=tmp_path,
    )
    assert result.returncode == 0
    assert seen['shell'] is False
    assert seen['command'] == ['fixture-child']
