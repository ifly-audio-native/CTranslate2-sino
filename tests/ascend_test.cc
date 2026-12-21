#include "test_utils.h"
#include "ctranslate2/allocator.h"
#include "ctranslate2/decoding_utils.h"
#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/ops/ops.h"
#include "ctranslate2/primitives.h"
#include "env.h"
#include <acl/acl.h>
#include <cmath>
#include <future>
#include <limits>

TEST(AscendIntegrationTest, CapabilityAndUnsupportedComputeType) {
  EXPECT_EQ(str_to_device("ascend"), Device::ASCEND);
  EXPECT_EQ(str_to_device("auto"), Device::ASCEND);
  EXPECT_EQ(device_to_str(Device::ASCEND), "ascend");
  EXPECT_TRUE(mayiuse_float16(Device::ASCEND));
  EXPECT_FALSE(mayiuse_int8(Device::ASCEND));
  EXPECT_FALSE(mayiuse_bfloat16(Device::ASCEND));
  EXPECT_THROW(resolve_compute_type(ComputeType::INT8_FLOAT16, ComputeType::FLOAT16,
                                    Device::ASCEND), std::invalid_argument);
  EXPECT_EQ(resolve_compute_type(ComputeType::AUTO, ComputeType::FLOAT32, Device::ASCEND),
            ComputeType::FLOAT16);
}

TEST(AscendIntegrationTest, DisableTokenRangesMergeAndReset) {
  StorageView logits({2, 6}, 1.f, Device::ASCEND);
  DisableTokens disable_tokens(logits, 0.f);
  disable_tokens.add_range(1, 2, 5);
  disable_tokens.add(0, 0);
  disable_tokens.add_range(0, 3, 4);
  disable_tokens.add_range(0, 1, 3);
  disable_tokens.add_range(1, 4, 6);
  disable_tokens.add(1, 2);
  disable_tokens.add_range(1, 0, 0);
  EXPECT_THROW(disable_tokens.add_range(0, 5, 7), std::invalid_argument);
  disable_tokens.apply();
  expect_storage_eq(logits, StorageView({2, 6}, std::vector<float>{0, 0, 0, 0, 1, 1,
                                                                 1, 1, 0, 0, 0, 0}));

  logits = StorageView({2, 6}, 1.f, Device::ASCEND);
  disable_tokens.add(1, 0);
  disable_tokens.apply();
  expect_storage_eq(logits, StorageView({2, 6}, std::vector<float>{1, 1, 1, 1, 1, 1,
                                                                 0, 1, 1, 1, 1, 1}));
}

TEST(AscendIntegrationTest, DecoderProjectionAndGemmCoefficients) {
  const auto device = Device::ASCEND;
  StorageView input({1, 384}, float16_t(1), device);
  StorageView weight({384, 384}, float16_t(1), device);
  StorageView output(DataType::FLOAT16, device);
  ops::Gemm(1.f, 0.f)(input, weight, output);
  expect_storage_eq(output, StorageView({1, 384}, float16_t(384)));

  StorageView a({2, 3}, float(2), device), b({3, 2}, float(1), device);
  StorageView c({2, 2}, float(4), device);
  ops::Gemm(0.5f, 0.25f)(a, b, c);
  expect_storage_eq(c, StorageView({2, 2}, float(4)));
}

TEST(AscendIntegrationTest, TransposedBatchedAttention) {
  const auto device = Device::ASCEND;
  StorageView q({2, 3, 4}, float16_t(2), device);
  StorageView k({2, 5, 4}, float16_t(1), device);
  StorageView dot(DataType::FLOAT16, device);
  ops::MatMul(false, true, 0.5f)(q, k, dot);
  expect_storage_eq(dot, StorageView({2, 3, 5}, float16_t(4)));
}

TEST(AscendIntegrationTest, FusedAttentionMatchesUnmaskedAttention) {
  if (read_string_from_env("CT2_ASCEND_FUSED_ATTENTION") != "all")
    GTEST_SKIP() << "Set CT2_ASCEND_FUSED_ATTENTION=all to exercise both fused kernels";

  auto make_input = [](dim_t length, float phase) {
    const Shape shape{2, 2, length, 64};
    std::vector<float16_t> data(2 * 2 * length * 64);
    for (size_t i = 0; i < data.size(); ++i)
      data[i] = float16_t(std::sin(float(i) * 0.073f + phase));
    return StorageView(shape, data, Device::ASCEND);
  };

  const auto keys = make_input(16, 0.7f);
  const auto values = make_input(16, 1.6f);
  for (const dim_t length : {1, 16}) {
    const auto queries = make_input(length, 0.f);
    StorageView scores(DataType::FLOAT16, Device::ASCEND);
    StorageView probabilities(DataType::FLOAT16, Device::ASCEND);
    StorageView reference(DataType::FLOAT16, Device::ASCEND);
    StorageView fused(DataType::FLOAT16, Device::ASCEND);
    const float scale = 0.125f;
    ops::MatMul(false, true, scale)(queries, keys, scores);
    ops::SoftMax()(scores, nullptr, probabilities);
    ops::MatMul()(probabilities, values, reference);
    ASSERT_TRUE(ops::FusedAttention()(queries, keys, values, nullptr, scale, false, fused));
    EXPECT_EQ(fused.shape(), queries.shape());
    expect_vector_eq(fused.to_float32().to(Device::CPU).to_vector<float>(),
                     reference.to_float32().to(Device::CPU).to_vector<float>(),
                     0.002f);
    const StorageView lengths = StorageView({2}, std::vector<int32_t>{16, 12});
    EXPECT_FALSE(ops::FusedAttention()(queries, keys, values, &lengths, scale, false, fused));
  }
}

TEST(AscendIntegrationTest, ScaledHalfAttentionDoesNotOverflowBeforeScaling) {
  StorageView q({2, 1, 64}, float16_t(64), Device::ASCEND);
  StorageView k({2, 1, 64}, float16_t(64), Device::ASCEND);
  StorageView output(DataType::FLOAT16, Device::ASCEND);
  // The unscaled dot product is 262144, but the final output fits in FP16.
  // Applying alpha after writing an FP16 intermediate incorrectly returns inf.
  ops::MatMul(false, true, 0.125f)(q, k, output);
  expect_storage_eq(output, StorageView({2, 1, 1}, float16_t(32768)));
}

TEST(AscendIntegrationTest, HalfBatchedGemmAppliesBetaBeforeOutputRounding) {
  StorageView a({2, 1, 64}, float16_t(64), Device::ASCEND);
  StorageView b({2, 1, 64}, float16_t(64), Device::ASCEND);
  StorageView c({2, 1, 1}, float16_t(32768), Device::ASCEND);
  primitives<Device::ASCEND>::gemm_batch_strided(false, true, 1, 1, 64,
    1.f, a.data<float16_t>(), 64, 64, b.data<float16_t>(), 64, 64,
    -8.f, c.data<float16_t>(), 1, 1, 2);
  expect_storage_eq(c, StorageView({2, 1, 1}, float16_t(0)));
}

TEST(AscendIntegrationTest, ScaledHalfGemmDoesNotOverflowBeforeScaling) {
  StorageView a({1, 64}, float16_t(64), Device::ASCEND);
  StorageView b({64, 1}, float16_t(64), Device::ASCEND);
  StorageView output(DataType::FLOAT16, Device::ASCEND);
  ops::Gemm(0.125f, 0.f)(a, b, output);
  expect_storage_eq(output, StorageView({1, 1}, float16_t(32768)));
}

TEST(AscendIntegrationTest, HalfGemmAppliesBetaBeforeOutputRounding) {
  StorageView a({1, 64}, float16_t(64), Device::ASCEND);
  StorageView b({64, 1}, float16_t(64), Device::ASCEND);
  StorageView output({1, 1}, float16_t(32768), Device::ASCEND);
  ops::Gemm(1.f, -8.f)(a, b, output);
  expect_storage_eq(output, StorageView({1, 1}, float16_t(0)));
}

TEST(AscendIntegrationTest, HalfBatchedGemmPreservesOutputStrides) {
  StorageView a({2, 2, 1}, float16_t(2), Device::ASCEND);
  StorageView b({2, 1, 2}, float16_t(3), Device::ASCEND);
  StorageView c({16}, float16_t(-1), Device::ASCEND);
  primitives<Device::ASCEND>::gemm_batch_strided(false, false, 2, 2, 1,
    0.5f, a.data<float16_t>(), 1, 2, b.data<float16_t>(), 2, 2,
    2.f, c.data<float16_t>(), 3, 8, 2);
  const float16_t one(1), padding(-1);
  expect_storage_eq(c, StorageView({16}, std::vector<float16_t>{
    one, one, padding, one, one, padding, padding, padding,
    one, one, padding, one, one, padding, padding, padding}));
}

TEST(AscendIntegrationTest, ScaledHalfBatchedGemmIgnoresNaNTargetAndPreservesPadding) {
  StorageView a({2,2,1},float16_t(2),Device::ASCEND);
  StorageView b({2,1,2},float16_t(3),Device::ASCEND);
  const float16_t nan(std::numeric_limits<float>::quiet_NaN()),padding(-1),three(3);
  StorageView c({16},std::vector<float16_t>{
    nan,nan,padding,nan,nan,padding,padding,padding,
    nan,nan,padding,nan,nan,padding,padding,padding},Device::ASCEND);
  primitives<Device::ASCEND>::gemm_batch_strided(false,false,2,2,1,
    0.5f,a.data<float16_t>(),1,2,b.data<float16_t>(),2,2,
    0.f,c.data<float16_t>(),3,8,2);
  expect_storage_eq(c,StorageView({16},std::vector<float16_t>{
    three,three,padding,three,three,padding,padding,padding,
    three,three,padding,three,three,padding,padding,padding}));
}

TEST(AscendIntegrationTest, WorkerStreamsShareModelBuffers) {
  StorageView weight({16, 16}, float16_t(1), Device::ASCEND);
  // Finish model loading before publishing the immutable weight to workers.
  synchronize_stream(Device::ASCEND);
  std::vector<std::future<std::vector<float>>> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back(std::async(std::launch::async, [&, i] {
      ScopedDeviceSetter scope(Device::ASCEND, 0);
      StorageView input({1, 16}, float16_t(i + 1), Device::ASCEND);
      StorageView output(DataType::FLOAT16, Device::ASCEND);
      for (int repeat = 0; repeat < 4; ++repeat)
        ops::Gemm(1.f, 0.f)(input, weight, output);
      return output.to_float32().to(Device::CPU).to_vector<float>();
    }));
  }
  for (int i = 0; i < 4; ++i)
    expect_vector_eq(workers[i].get(), std::vector<float>(16, 16.f * (i + 1)), 0.f);
}

TEST(AscendIntegrationTest, DeviceScopeRestoresPreviousDevice) {
  if (get_device_count(Device::ASCEND) < 2)
    GTEST_SKIP() << "Two visible devices are required";
  set_device_index(Device::ASCEND, 0);
  {
    ScopedDeviceSetter scope(Device::ASCEND, 1);
    StorageView buffer({8}, float(7), Device::ASCEND);
    EXPECT_EQ(buffer.device_index(), 1);
    expect_storage_eq(buffer, StorageView({8}, float(7)));
  }
  EXPECT_EQ(get_device_index(Device::ASCEND), 0);
}

TEST(AscendIntegrationTest, RebindsAfterExternalContextSwitch) {
  set_device_index(Device::ASCEND, 0);
  StorageView input({8}, float(3), Device::ASCEND);
  StorageView output({8}, DataType::FLOAT32, Device::ASCEND);
  aclrtContext original = nullptr;
  ASSERT_EQ(aclrtGetCurrentContext(&original), ACL_SUCCESS);
  aclrtContext external = nullptr;
  ASSERT_EQ(aclrtCreateContext(&external, 0), ACL_SUCCESS);
  ASSERT_EQ(aclrtSetCurrentContext(external), ACL_SUCCESS);
  // Both buffers already exist: no allocation/device setter can hide a stale
  // cached context in the actual operator dispatch.
  ops::Add()(input, input, output);
  aclrtContext rebound = nullptr;
  EXPECT_EQ(aclrtGetCurrentContext(&rebound), ACL_SUCCESS);
  EXPECT_EQ(rebound, original);
  expect_storage_eq(output, StorageView({8}, float(6)));
  EXPECT_EQ(aclrtDestroyContext(external), ACL_SUCCESS);
}

TEST(AscendIntegrationTest, TemporaryReusePreservesStreamOrder) {
  StorageView input({4096}, float(1), Device::ASCEND);
  StorageView output({4096}, DataType::FLOAT32, Device::ASCEND);
  for (int i = 0; i < 64; ++i) {
    StorageView temporary({4096}, float(i), Device::ASCEND);
    ops::Add()(temporary, input, output);
    // No host read/synchronization before this temporary is released/reused.
  }
  expect_storage_eq(output, StorageView({4096}, float(64)));
}

TEST(AscendIntegrationTest, GrowingTemporariesPreserveStreamOrderAndLogicalBounds) {
  constexpr dim_t guard=8,max_size=65536+63*128;
  StorageView backing({max_size+2*guard},float16_t(-1),Device::ASCEND);
  for(int i=0;i<64;++i) {
    const dim_t size=65536+i*128;
    StorageView input({size},float16_t(i+1),Device::ASCEND);
    StorageView output(DataType::FLOAT16,Device::ASCEND);
    output.view(backing.data<float16_t>()+guard,{size});
    ops::Add()(input,input,output);
    // Release and reuse growing blocks while their reads are still queued.
  }
  std::vector<float16_t> expected(max_size+2*guard,float16_t(128));
  for(dim_t i=0;i<guard;++i) expected[i]=expected[max_size+guard+i]=float16_t(-1);
  expect_storage_eq(backing,StorageView({max_size+2*guard},expected));
}

TEST(AscendIntegrationTest, ContiguousSplitKeepsOwnedOutputs) {
  std::vector<float> values(36);
  for(size_t i=0;i<values.size();++i) values[i]=float(i);
  for(auto type:{DataType::FLOAT32,DataType::FLOAT16}) {
    auto host=StorageView({1,6,2,3},values).to(type);
    auto input=host.to(Device::ASCEND);
    StorageView a(type,Device::ASCEND),b(type,Device::ASCEND),c(type,Device::ASCEND);
    StorageView ea(type),eb(type),ec(type);
    ops::Split(-3,{1,2,3})(host,ea,eb,ec);
    ops::Split(-3,{1,2,3})(input,a,b,c);
    input.release();
    auto overwrite=StorageView({1,6,2,3},std::vector<float>(36,999)).to(type).to(Device::ASCEND);
    expect_storage_eq(a,ea);expect_storage_eq(b,eb);expect_storage_eq(c,ec);
  }
}

TEST(AscendIntegrationTest, BatchedSplitPreservesInterleavedRows) {
  std::vector<float> values(72);
  for(size_t i=0;i<values.size();++i) values[i]=float(i);
  StorageView host({2,6,2,3},values),input=host.to(Device::ASCEND);
  StorageView a(DataType::FLOAT32,Device::ASCEND),b(a.dtype(),a.device()),c(a.dtype(),a.device());
  StorageView ea(DataType::FLOAT32),eb(DataType::FLOAT32),ec(DataType::FLOAT32);
  ops::Split(1,{1,2,3})(host,ea,eb,ec);
  ops::Split(1,{1,2,3})(input,a,b,c);
  expect_storage_eq(a,ea);expect_storage_eq(b,eb);expect_storage_eq(c,ec);
}

TEST(AscendIntegrationTest, ContiguousSlideKeepsOwnedOutput) {
  for(auto type:{DataType::FLOAT32,DataType::FLOAT16}) {
    auto input=StorageView({1,1,10},std::vector<float>{1,2,3,4,5,6,7,8,9,10}).to(type).to(Device::ASCEND);
    StorageView output(type,Device::ASCEND);
    ops::Slide(-1,2,5)(input,output);
    input.release();
    auto overwrite=StorageView({1,1,10},std::vector<float>(10,999)).to(type).to(Device::ASCEND);
    expect_storage_eq(output,StorageView({1,1,5},std::vector<float>{3,4,5,6,7}).to(type));
  }
}

TEST(AscendIntegrationTest, IndexedFillPreservesUnselectedValuesWithDuplicateIndices) {
  auto verify=[](auto fill) {
    using T=decltype(fill);
    std::vector<T> values{T(0),T(1),T(2),T(3),T(4),T(5),T(6),T(7)};
    StorageView input({8},values,Device::ASCEND);
    StorageView ids({10},std::vector<int32_t>{4,0,2,2,4,1,0,2,2,1},Device::ASCEND);
    primitives<Device::ASCEND>::indexed_fill(input.data<T>(),fill,ids.data<int32_t>(),ids.size());
    primitives<Device::ASCEND>::indexed_fill(input.data<T>(),fill,nullptr,0);
    for(int i:{0,1,2,4}) values[i]=fill;
    expect_storage_eq(input,StorageView({8},values));
  };
  verify(float16_t(-std::numeric_limits<float>::infinity()));
  verify(-std::numeric_limits<float>::infinity());
  verify(int32_t(-7));verify(int16_t(-7));verify(int8_t(-7));
}

TEST(AscendIntegrationTest, PendingTemporaryCanBeReleasedByAnotherWorker) {
  std::promise<StorageView> transfer;
  auto transferred = transfer.get_future();
  std::promise<void> released;
  auto release_done = released.get_future();
  auto producer = std::async(std::launch::async, [&] {
    StorageView temporary({262144}, float(2), Device::ASCEND);
    StorageView output({262144}, DataType::FLOAT32, Device::ASCEND);
    for (int i = 0; i < 32; ++i) ops::Add()(temporary, temporary, output);
    transfer.set_value(std::move(temporary));
    release_done.wait();
    return output.to(Device::CPU).to_vector<float>();
  });
  auto temporary = transferred.get();
  temporary.release();
  released.set_value();
  expect_vector_eq(producer.get(), std::vector<float>(262144, 4), 0.f);
}

TEST(AscendIntegrationTest, ClearAllocatorCacheFromAnotherWorker) {
  std::promise<void> ready;
  auto initialized = ready.get_future();
  std::promise<void> cleared;
  auto clear_done = cleared.get_future();
  auto worker = std::async(std::launch::async, [&] {
    {
      StorageView temporary({4096}, float(7), Device::ASCEND);
    }
    ready.set_value();
    clear_done.wait();
    StorageView after_clear({4096}, float(9), Device::ASCEND);
    return after_clear.to(Device::CPU).to_vector<float>();
  });
  initialized.wait();
  get_allocator<Device::ASCEND>().clear_cache();
  cleared.set_value();
  expect_vector_eq(worker.get(), std::vector<float>(4096, 9), 0.f);
}

TEST(AscendIntegrationTest, NucleusSamplingKeepsThresholdCrossingToken) {
  const float masked = -std::numeric_limits<float>::infinity();
  StorageView input({1, 4}, std::vector<float>{5, 4, 1, -1}, Device::ASCEND);
  StorageView output(Device::ASCEND);
  ops::TopPMask(0.8f, masked)(input, output);
  expect_storage_eq(output, StorageView({1, 4}, std::vector<float>{5, 4, masked, masked}));
}

TEST(AscendIntegrationTest, FullyMaskedSoftmaxDoesNotReturnNaN) {
  StorageView input({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, Device::ASCEND);
  StorageView lengths({2}, std::vector<int32_t>{0, 1}, Device::ASCEND);
  StorageView output(Device::ASCEND);
  ops::SoftMax()(input, lengths, output);
  expect_storage_eq(output, StorageView({2, 3}, std::vector<float>{0, 0, 0, 1, 0, 0}));
}
