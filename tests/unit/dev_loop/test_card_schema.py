# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

CARD_SCHEMA = Path('docs/dev-loop/card.schema.json')


def _card(*, status: str, acceptance):
    return {
        'schema_version': 1,
        'case_id': 'alpha-open',
        'status': status,
        'kernel_name': 'alpha',
        'backend': 'GPU',
        'layout': 'ALL_LAYOUT',
        'dtype': 'float',
        'source': 'paddle/phi/kernels/gpu/alpha_kernel.cu',
        'entry': 'phi::AlphaKernel',
        'entry_type': None,
        'target_path': 'docs/dev-loop/work/alpha-open.json',
        'implementation_kind': 'gpu',
        'session_id': 'session-1',
        'acceptance': acceptance,
        'gap_classes': ['function-model-missing'],
        'repair_attempts': 1,
        'max_repair_attempts': 3,
        'next': 'analyze',
        'notes': 'resume',
    }


def _validator():
    schema = json.loads(CARD_SCHEMA.read_text(encoding='utf-8'))
    return Draft202012Validator(schema)


def test_closed_bug_card_validates():
    _validator().validate(_card(status='closed', acceptance='BUG'))


def test_closed_unknown_card_is_rejected():
    with pytest.raises(ValidationError):
        _validator().validate(_card(status='closed', acceptance='UNKNOWN'))


def test_open_unknown_card_validates():
    _validator().validate(_card(status='open', acceptance='UNKNOWN'))


def test_skipped_unknown_card_validates():
    _validator().validate(_card(status='skipped', acceptance='UNKNOWN'))
