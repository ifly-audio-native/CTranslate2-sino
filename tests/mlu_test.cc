#include "test_utils.h"

#include "ctranslate2/ops/conv1d.h"
#include "ctranslate2/ops/gemm.h"
#include "ctranslate2/ops/matmul.h"
#include "ctranslate2/ops/softmax.h"

class MluWhisperOpsTest : public ::testing::TestWithParam<DataType> {
protected:
  void SetUp() override {
    if (get_device_count(Device::MLU) == 0)
      GTEST_SKIP() << "No visible MLU device";
  }

  StorageView to_mlu(const StorageView& x) const {
    return x.to(GetParam()).to(Device::MLU);
  }

  void check(const StorageView& actual, const StorageView& expected) const {
    ASSERT_EQ(actual.device(), Device::MLU);
    ASSERT_EQ(actual.dtype(), GetParam());
    expect_storage_eq(actual.to(Device::CPU).to(DataType::FLOAT32), expected,
                      GetParam() == DataType::FLOAT16 ? 1e-3f : 1e-5f);
  }
};

TEST_P(MluWhisperOpsTest, GemmAndBatchedMatmul) {
  const StorageView input({2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
  const StorageView weights({2, 2, 2}, std::vector<float>{1, 0, 0, 2, 0, 1, 2, 0});
  StorageView result(GetParam(), Device::MLU);
  StorageView expected;
  ops::MatMul(false, true)(input, weights, expected);
  ops::MatMul(false, true)(to_mlu(input), to_mlu(weights), result);
  check(result, expected);

  const StorageView projection({2, 2}, std::vector<float>{1, 2, 3, 4});
  ops::Gemm(1, 0, false, true)(input, projection, expected);
  ops::Gemm(1, 0, false, true)(to_mlu(input), to_mlu(projection), result);
  check(result, expected);
}

TEST_P(MluWhisperOpsTest, ConvAndSoftmax) {
  const StorageView input({1, 1, 4}, std::vector<float>{1, 2, 3, 4});
  const StorageView weights({1, 1, 2}, std::vector<float>{1, 2});
  StorageView result(GetParam(), Device::MLU);
  StorageView expected;
  ops::Conv1D()(input, weights, expected);
  ops::Conv1D()(to_mlu(input), to_mlu(weights), result);
  check(result, expected);

  ops::SoftMax()(expected);
  ops::SoftMax()(result);
  check(result, expected);
}

INSTANTIATE_TEST_SUITE_P(MLU, MluWhisperOpsTest,
                         ::testing::Values(DataType::FLOAT32, DataType::FLOAT16));
