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

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import NewType

InventoryId = NewType('InventoryId', str)


class AnalysisResult(str, Enum):
    SUPPORTED_STATIC = 'supported_static'
    CLEAN_REJECT = 'clean_reject'
    BUG = 'bug'
    UNKNOWN = 'unknown'


class Confidence(str, Enum):
    HIGH = 'high'
    MEDIUM = 'medium'
    LOW = 'low'


@dataclass(frozen=True)
class KernelVariant:
    kernel_name: str
    backend: str
    layout: str
    dtype: str
    source: Path
    line: int
    implementation: str

    @property
    def inventory_id(self) -> InventoryId:
        return InventoryId(
            f'{self.kernel_name}/{self.backend}/{self.layout}/{self.dtype}/'
            f'{self.source.as_posix()}:{self.line}'
        )

    def to_dict(self) -> dict[str, str | int]:
        return {
            'inventory_id': self.inventory_id,
            'kernel_name': self.kernel_name,
            'backend': self.backend,
            'layout': self.layout,
            'dtype': self.dtype,
            'implementation': self.implementation,
            'source': self.source.as_posix(),
            'line': self.line,
        }
