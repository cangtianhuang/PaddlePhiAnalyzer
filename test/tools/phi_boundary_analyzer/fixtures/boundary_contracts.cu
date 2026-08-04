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

struct ContractTensor {
  int64_t numel() const;
};

__global__ void ContractDeviceKernel(int64_t count) {}

void ThirdPartyBoundaryCall(const ContractTensor& input);

void ZeroGridCase(const ContractTensor& input) {
  ContractDeviceKernel<<<0, 256>>>(input.numel());
}

void RejectLargeCase(const ContractTensor& input) {
  const int64_t count = input.numel();
  if (count > 2147483647) {
    return;
  }
  ContractDeviceKernel<<<1, 256>>>(count);
}

void NarrowIntCase(const ContractTensor& input) {
  const int count = static_cast<int>(input.numel());
  ContractDeviceKernel<<<1, 256>>>(count);
}

void IrrelevantNarrowCase(const ContractTensor& input) {
  const int ignored = static_cast<int>(input.numel());
  ContractDeviceKernel<<<1, 256>>>(input.numel());
}

void OpaqueCallCase(const ContractTensor& input) {
  ThirdPartyBoundaryCall(input);
  ContractDeviceKernel<<<1, 256>>>(input.numel());
}

void LegalLaunchCase(const ContractTensor& input) {
  ContractDeviceKernel<<<1, 256>>>(input.numel());
}
