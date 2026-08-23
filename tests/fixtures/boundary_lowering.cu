// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>

#ifdef PHI_BOUNDARY_STANDALONE_CUDA
#define __global__ __attribute__((global))
using size_t = decltype(sizeof(0));
struct dim3 {
  constexpr dim3(unsigned int x = 1,  // NOLINT(runtime/explicit)
                 unsigned int y = 1,
                 unsigned int z = 1)
      : x(x), y(y), z(z) {}
  unsigned int x;
  unsigned int y;
  unsigned int z;
};
extern "C" unsigned int __cudaPushCallConfiguration(dim3 grid,
                                                    dim3 block,
                                                    size_t shared = 0,
                                                    void* stream = nullptr);
#endif

struct TensorMeta {
  int64_t numel() const;
  int64_t dim(int index) const;
};

__global__ void DeviceKernel(int64_t count) {}

template <typename T>
void DependentCallFixture(T value) {
  DependentBoundaryCall<T>(value);
}

void BoundaryKernel(const TensorMeta& input) {
  int64_t count = input.numel();
  if (count == 0) {
    return;
  }

  int blocks = static_cast<int>((count + 255) / 256);
  if (input.dim(0) > 0) {
    DeviceKernel<<<blocks, 256>>>(count);
  }

  while (blocks > 0) {
    break;
  }

  bool enabled = true;
  int statement_value = ({
    int local = 2;
    local;
  });

  for (int index = 0; index < 4; ++index) {
    enabled = index < 2;
  }
}
