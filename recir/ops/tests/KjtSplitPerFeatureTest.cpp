// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include "recir/ops/kjt_split_per_feature.h"

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include <string>
#include <tuple>
#include <vector>

namespace facebook::recir {
namespace {

// Per-sequence reference for the jagged concat and split layouts.
at::Tensor sequenceValues(
    const at::Tensor& values,
    const std::optional<at::Tensor>& offsets,
    int64_t sequence) {
  if (!offsets.has_value()) {
    return values.select(0, sequence);
  }
  return values.slice(
      0,
      (*offsets)[sequence].item<int64_t>(),
      (*offsets)[sequence + 1].item<int64_t>());
}

at::Tensor referenceConcat2DJagged(
    const at::Tensor& valuesA,
    const at::Tensor& valuesB,
    const std::optional<at::Tensor>& offsetsA,
    const std::optional<at::Tensor>& offsetsB,
    bool isReplace,
    int64_t numPrefix) {
  const auto batchSize =
      offsetsA.has_value() ? offsetsA->numel() - 1 : offsetsB->numel() - 1;
  std::vector<at::Tensor> parts;
  for (int64_t sequence = 0; sequence < batchSize; ++sequence) {
    const auto a = sequenceValues(valuesA, offsetsA, sequence);
    const auto b = sequenceValues(valuesB, offsetsB, sequence);
    if (isReplace) {
      parts.push_back(a.slice(0, 0, a.size(0) - b.size(0)));
      parts.push_back(b);
    } else {
      parts.push_back(b.slice(0, 0, numPrefix));
      parts.push_back(a);
      parts.push_back(b.slice(0, numPrefix));
    }
  }
  const auto result = at::cat(parts, 0);
  return isReplace && valuesA.dim() == 3 ? result.view_as(valuesA) : result;
}

std::tuple<at::Tensor, at::Tensor> referenceSplit2DJagged(
    const at::Tensor& values,
    const at::Tensor& lengthsA,
    const at::Tensor& lengthsB,
    int64_t numPrefix) {
  std::vector<at::Tensor> partsA;
  std::vector<at::Tensor> partsB;
  int64_t start = 0;
  for (int64_t sequence = 0; sequence < lengthsA.numel(); ++sequence) {
    const auto lengthA = lengthsA[sequence].item<int64_t>();
    const auto lengthB = lengthsB[sequence].item<int64_t>();
    const auto rows = values.slice(0, start, start + lengthA + lengthB);
    partsA.push_back(rows.slice(0, numPrefix, numPrefix + lengthA));
    partsB.push_back(rows.slice(0, 0, numPrefix));
    partsB.push_back(rows.slice(0, numPrefix + lengthA));
    start += lengthA + lengthB;
  }
  return {at::cat(partsA, 0), at::cat(partsB, 0)};
}

at::Tensor lengthsToOffsets(const at::Tensor& lengths) {
  return at::cat({at::zeros({1}, lengths.options()), lengths.cumsum(0)});
}

// Lengths include zeros and values at or above the prefix size.
std::tuple<at::Tensor, at::Tensor>
randomLengths(int64_t batchSize, int64_t numPrefix, int64_t seed) {
  at::manual_seed(seed);
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto lengthsA = at::randint(0, 6, {batchSize}, options);
  const auto lengthsB =
      at::randint(numPrefix, numPrefix + 6, {batchSize}, options);
  return {lengthsA, lengthsB};
}

void expectConcatSplitMatchesReference(int64_t batchSize, int64_t numPrefix) {
  const auto [lengthsA, lengthsB] =
      randomLengths(batchSize, numPrefix, batchSize * 10 + numPrefix);
  const auto offsetsA = lengthsToOffsets(lengthsA);
  const auto offsetsB = lengthsToOffsets(lengthsB);
  const auto numRowsA = lengthsA.sum().item<int64_t>();
  const auto numRowsB = lengthsB.sum().item<int64_t>();
  const auto floatOptions = at::TensorOptions().dtype(at::kFloat);
  const auto valuesA = at::randn({numRowsA, 4}, floatOptions);
  const auto valuesB = at::randn({numRowsB, 4}, floatOptions);

  const auto concatenated =
      concat2DJagged(0, valuesA, valuesB, offsetsA, offsetsB, false, numPrefix);
  EXPECT_TRUE(concatenated.equal(referenceConcat2DJagged(
      valuesA, valuesB, offsetsA, offsetsB, false, numPrefix)));

  const auto [splitA, splitB] = split2DJagged(
      concatenated,
      0,
      offsetsA.to(at::kInt),
      offsetsB.to(at::kInt),
      numRowsA,
      numRowsB,
      false,
      false,
      0,
      numPrefix,
      batchSize);
  const auto [expectedA, expectedB] =
      referenceSplit2DJagged(concatenated, lengthsA, lengthsB, numPrefix);
  EXPECT_TRUE(splitA.equal(expectedA));
  EXPECT_TRUE(splitB.equal(expectedB));
  EXPECT_TRUE(splitA.equal(valuesA));
  EXPECT_TRUE(splitB.equal(valuesB));
}

TEST(JaggedConcatSplitTest, MatchesPerSequenceReference) {
  for (const int64_t batchSize : {1, 7, 64}) {
    for (const int64_t numPrefix : {0, 1, 2}) {
      SCOPED_TRACE(
          "batch size " + std::to_string(batchSize) + ", prefix " +
          std::to_string(numPrefix));
      expectConcatSplitMatchesReference(batchSize, numPrefix);
    }
  }
}

TEST(JaggedConcatSplitTest, ReplacesSuffixLikeReference) {
  const auto [lengthsB, extraA] = randomLengths(9, 0, 3);
  const auto lengthsA = lengthsB + extraA;
  const auto offsetsA = lengthsToOffsets(lengthsA);
  const auto offsetsB = lengthsToOffsets(lengthsB);
  const auto floatOptions = at::TensorOptions().dtype(at::kFloat);
  const auto valuesA =
      at::randn({lengthsA.sum().item<int64_t>(), 3}, floatOptions);
  const auto valuesB =
      at::randn({lengthsB.sum().item<int64_t>(), 3}, floatOptions);

  EXPECT_TRUE(concat2DJagged(0, valuesA, valuesB, offsetsA, offsetsB, true, 0)
                  .equal(referenceConcat2DJagged(
                      valuesA, valuesB, offsetsA, offsetsB, true, 0)));
}

TEST(JaggedConcatSplitTest, ReplacesDenseSuffixLikeReference) {
  const auto lengthsB =
      at::tensor({0, 2, 4, 1}, at::TensorOptions().dtype(at::kLong));
  const auto offsetsB = lengthsToOffsets(lengthsB);
  const auto floatOptions = at::TensorOptions().dtype(at::kFloat);
  const auto valuesA = at::randn({4, 4, 3}, floatOptions);
  const auto valuesB = at::randn({7, 3}, floatOptions);

  const auto result =
      concat2DJagged(0, valuesA, valuesB, std::nullopt, offsetsB, true, 0);

  EXPECT_EQ(result.sizes(), valuesA.sizes());
  EXPECT_TRUE(result.equal(referenceConcat2DJagged(
      valuesA, valuesB, std::nullopt, offsetsB, true, 0)));
}

TEST(JaggedConcatSplitTest, HandlesDenseSidesLikeReference) {
  const auto [lengthsA, lengthsB] = randomLengths(5, 0, 11);
  const auto offsetsA = lengthsToOffsets(lengthsA);
  const auto offsetsB = lengthsToOffsets(lengthsB);
  const auto floatOptions = at::TensorOptions().dtype(at::kFloat);
  const auto denseA = at::randn({5, 3, 2}, floatOptions);
  const auto denseB = at::randn({5, 3, 2}, floatOptions);
  const auto jaggedA =
      at::randn({lengthsA.sum().item<int64_t>(), 2}, floatOptions);
  const auto jaggedB =
      at::randn({lengthsB.sum().item<int64_t>(), 2}, floatOptions);
  const auto denseLengths = at::full({5}, 3, lengthsA.options());

  const auto denseLeft =
      concat2DJagged(0, denseA, jaggedB, std::nullopt, offsetsB, false, 0);
  EXPECT_TRUE(denseLeft.equal(referenceConcat2DJagged(
      denseA, jaggedB, std::nullopt, offsetsB, false, 0)));
  const auto [leftA, leftB] = split2DJagged(
      denseLeft,
      0,
      offsetsB,
      offsetsB,
      0,
      jaggedB.size(0),
      true,
      false,
      3,
      0,
      5);
  EXPECT_TRUE(leftA.equal(denseA));
  EXPECT_TRUE(leftB.equal(jaggedB));

  const auto denseRight =
      concat2DJagged(0, jaggedA, denseB, offsetsA, std::nullopt, false, 0);
  EXPECT_TRUE(denseRight.equal(referenceConcat2DJagged(
      jaggedA, denseB, offsetsA, std::nullopt, false, 0)));
  const auto [rightA, rightB] = split2DJagged(
      denseRight,
      0,
      offsetsA,
      offsetsA,
      jaggedA.size(0),
      0,
      false,
      true,
      3,
      0,
      5);
  EXPECT_TRUE(rightA.equal(jaggedA));
  EXPECT_TRUE(rightB.equal(denseB));
  const auto [expectedA, expectedB] =
      referenceSplit2DJagged(denseRight, lengthsA, denseLengths, 0);
  EXPECT_TRUE(rightA.equal(expectedA));
  EXPECT_TRUE(rightB.reshape({-1, 2}).equal(expectedB));
}

TEST(JaggedConcatSplitTest, RejectsMismatchedSplitLengths) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto offsets = at::tensor({0, 1, 3}, options);
  const auto values = at::zeros({6, 1}, at::TensorOptions().dtype(at::kFloat));

  EXPECT_THROW(
      split2DJagged(values, 0, offsets, offsets, 3, 2, false, false, 0, 0, 2),
      c10::Error);
}

TEST(KjtSplitPerFeatureTest, SplitsValuesAtPerFeatureOffsets) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto values = at::arange(12, options);
  const auto offsets = at::tensor({0, 2, 5, 5, 10, 11, 12}, options);

  const auto result = kjtSplitPerFeature(values, offsets, 2, 3);

  ASSERT_EQ(result.size(), 3);
  EXPECT_TRUE(result[0].equal(at::tensor({0, 1, 2, 3, 4}, options)));
  EXPECT_TRUE(result[1].equal(at::tensor({5, 6, 7, 8, 9}, options)));
  EXPECT_TRUE(result[2].equal(at::tensor({10, 11}, options)));
}

TEST(KjtSplitPerFeatureTest, UsesRuntimeStrideWhenTracedStrideIsStale) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto values = at::arange(5, options);
  const auto offsets = at::tensor({0, 2, 5}, options);

  const auto result = kjtSplitPerFeature(values, offsets, 16, 2);

  ASSERT_EQ(result.size(), 2);
  EXPECT_TRUE(result[0].equal(at::tensor({0, 1}, options)));
  EXPECT_TRUE(result[1].equal(at::tensor({2, 3, 4}, options)));
}

TEST(KjtSplitPerFeatureTest, SplitsFromNonzeroInt32Offsets) {
  const auto values = at::arange(8, at::TensorOptions().dtype(at::kFloat));
  const auto offsets =
      at::tensor({2, 3, 3, 7}, at::TensorOptions().dtype(at::kInt));

  const auto result = kjtSplitPerFeature(values, offsets, 1, 3);

  ASSERT_EQ(result.size(), 3);
  EXPECT_TRUE(result[0].equal(values.slice(0, 2, 3)));
  EXPECT_TRUE(result[1].equal(values.slice(0, 3, 3)));
  EXPECT_TRUE(result[2].equal(values.slice(0, 3, 7)));
}

TEST(KjtSplitPerFeatureTest, OutputsDoNotAliasValues) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  auto values = at::arange(4, options);
  const auto offsets = at::tensor({0, 1, 4}, options);

  const auto result = kjtSplitPerFeature(values, offsets, 1, 2);
  values.fill_(-1);

  EXPECT_TRUE(result[0].equal(at::tensor({0}, options)));
  EXPECT_TRUE(result[1].equal(at::tensor({1, 2, 3}, options)));
}

TEST(KjtSplitPerFeatureTest, RejectsUnevenRuntimeStride) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto values = at::arange(4, options);
  const auto offsets = at::tensor({0, 1, 2, 4}, options);

  EXPECT_THROW(kjtSplitPerFeature(values, offsets, 2, 2), c10::Error);
}

TEST(KjtLengthsPerFeatureTest, DerivesStrideFromRuntimeOffsets) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto offsets = at::tensor({0, 2, 5}, options);

  const auto result = kjtLengthsPerFeature(offsets, 2);

  ASSERT_EQ(result.size(), 2);
  EXPECT_TRUE(result[0].equal(at::tensor({2}, options)));
  EXPECT_TRUE(result[1].equal(at::tensor({3}, options)));
}

TEST(KjtLengthsPerFeatureTest, ReturnsEmptyLengthsForEmptyBatch) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto offsets = at::tensor({0}, options);

  const auto result = kjtLengthsPerFeature(offsets, 2);

  ASSERT_EQ(result.size(), 2);
  EXPECT_EQ(result[0].numel(), 0);
  EXPECT_EQ(result[1].numel(), 0);
}

TEST(KjtLengthsPerFeatureTest, RejectsUnevenRuntimeStride) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto offsets = at::tensor({0, 1, 2, 3}, options);

  EXPECT_THROW(kjtLengthsPerFeature(offsets, 2), c10::Error);
}

TEST(Concat2DJaggedTest, ConcatenatesJaggedValuesWithRightPrefix) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto valuesA = at::tensor({10, 11, 20}, options).reshape({3, 1});
  const auto valuesB = at::tensor({1, 2, 3, 4, 5}, options).reshape({5, 1});
  const auto offsetsA = at::tensor({0, 2, 3}, options);
  const auto offsetsB = at::tensor({0, 3, 5}, options);

  const auto result =
      concat2DJagged(5, valuesA, valuesB, offsetsA, offsetsB, false, 1);

  const auto expected =
      at::tensor({1, 10, 11, 2, 3, 4, 20, 5}, options).reshape({8, 1});
  EXPECT_TRUE(result.equal(expected));
}

TEST(Concat2DJaggedTest, ReplacesJaggedSuffix) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto valuesA =
      at::tensor({10, 11, 12, 20, 21}, options).reshape({5, 1});
  const auto valuesB = at::tensor({1, 2, 3}, options).reshape({3, 1});
  const auto offsetsA = at::tensor({0, 3, 5}, options);
  const auto offsetsB = at::tensor({0, 1, 3}, options);

  const auto result =
      concat2DJagged(3, valuesA, valuesB, offsetsA, offsetsB, true, 0);

  const auto expected = at::tensor({10, 11, 1, 2, 3}, options).reshape({5, 1});
  EXPECT_TRUE(result.equal(expected));
}

TEST(Concat2DJaggedTest, SupportsDenseLeftValues) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto valuesA = at::tensor({10, 11, 20, 21}, options).reshape({2, 2, 1});
  const auto valuesB = at::tensor({1, 2, 3}, options).reshape({3, 1});
  const auto offsetsB = at::tensor({0, 1, 3}, options);

  const auto result =
      concat2DJagged(4, valuesA, valuesB, std::nullopt, offsetsB, false, 0);

  const auto expected =
      at::tensor({10, 11, 1, 20, 21, 2, 3}, options).reshape({7, 1});
  EXPECT_TRUE(result.equal(expected));
}

TEST(WeightedLayerNormTest, AppliesLearnableNormalization) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  const auto x = at::tensor({1.0, 3.0, 2.0, 6.0}, options).reshape({2, 2});
  const auto weight = at::tensor({2.0, 3.0}, options);
  const auto bias = at::tensor({1.0, -1.0}, options);

  const auto [result, mean, reciprocalStd] = weightedLayerNorm(
      x, weight, bias, 0.0, std::nullopt, std::nullopt, false);

  EXPECT_TRUE(result.equal(
      at::tensor({-1.0, 2.0, -1.0, 2.0}, options).reshape({2, 2})));
  EXPECT_TRUE(mean.equal(at::tensor({2.0, 4.0}, options)));
  EXPECT_TRUE(reciprocalStd.equal(at::tensor({1.0, 0.5}, options)));
}

TEST(TritonAddMmTest, AddsBroadcastBias) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  const auto x = at::tensor({1.0, 2.0, 3.0, 4.0}, options).reshape({2, 2});
  const auto weight = at::tensor({1.0, 2.0, 3.0, 4.0}, options).reshape({2, 2});
  const auto bias = at::tensor({10.0, 20.0}, options);

  const auto result = tritonAddMm(x, weight, bias);

  EXPECT_TRUE(result.equal(
      at::tensor({17.0, 30.0, 25.0, 42.0}, options).reshape({2, 2})));
}

TEST(JaggedDenseBmmAddTest, MultipliesEachJaggedBatchAndAddsBias) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  const auto offsets =
      at::tensor({0, 2, 3}, at::TensorOptions().dtype(at::kLong));
  const auto jagged =
      at::tensor({1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, options).reshape({3, 2});
  const auto dense =
      at::tensor({1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0}, options)
          .reshape({2, 2, 2});
  const auto bias =
      at::tensor({10.0, 20.0, 30.0, 40.0}, options).reshape({2, 2});

  const auto [result, batchSize, inputDimension, outputDimension] =
      jaggedDenseBmmAdd(2, offsets, jagged, dense, bias, false);

  EXPECT_TRUE(result.equal(
      at::tensor({11.0, 22.0, 13.0, 24.0, 40.0, 58.0}, options)
          .reshape({3, 2})));
  EXPECT_EQ(batchSize, 2);
  EXPECT_EQ(inputDimension, 2);
  EXPECT_EQ(outputDimension, 2);
}

TEST(AddTimestampPositionEmbeddingsTest, AddsPositionAndTimestampBuckets) {
  const auto floatOptions = at::TensorOptions().dtype(at::kFloat);
  const auto longOptions = at::TensorOptions().dtype(at::kLong);
  const auto sequenceEmbeddings = at::zeros({3, 1}, floatOptions);
  const auto sequenceOffsets = at::tensor({0, 3}, longOptions);
  const auto positionEmbeddings =
      at::tensor({0.0, 10.0, 20.0, 30.0, 40.0}, floatOptions).reshape({5, 1});
  const auto timestampEmbeddings =
      at::arange(2049, floatOptions).unsqueeze(1) * 100.0;
  const auto timestamps =
      at::tensor({10.0, 40.0, 70.0}, floatOptions).reshape({1, 3});
  const auto sequenceLengths = at::tensor({3}, longOptions);

  const auto [result, sortedPositions, positionOrder, sortedTimes, timeOrder] =
      addTimestampPositionEmbeddings(
          sequenceEmbeddings,
          sequenceOffsets,
          positionEmbeddings,
          timestampEmbeddings,
          timestamps,
          sequenceLengths,
          std::nullopt,
          3,
          1,
          false,
          "sqrt");

  EXPECT_TRUE(result.equal(
      at::tensor({100.0, 30.0, 20.0}, floatOptions).reshape({3, 1})));
  const auto intOptions = at::TensorOptions().dtype(at::kInt);
  EXPECT_TRUE(sortedPositions.equal(at::tensor({0, 2, 3}, intOptions)));
  EXPECT_TRUE(sortedTimes.equal(at::tensor({0, 0, 1}, intOptions)));
  EXPECT_EQ(positionOrder.numel(), 3);
  EXPECT_EQ(timeOrder.numel(), 3);
}

// Per-sequence reference: the loop the serving op used before it was
// vectorized.
std::tuple<at::Tensor, at::Tensor, at::Tensor> referenceTimestampPosition(
    const at::Tensor& sequenceEmbeddings,
    const at::Tensor& sequenceOffsets,
    const at::Tensor& positionEmbeddings,
    const at::Tensor& timestampEmbeddings,
    const at::Tensor& timestamps,
    const at::Tensor& sequenceLengths,
    const std::optional<at::Tensor>& numTargets,
    int64_t maxContextualSeqLen,
    bool interleaveTargets,
    const std::string& timeBucketFunction) {
  std::vector<at::Tensor> outputs, positions, times;
  const auto indexOptions = sequenceEmbeddings.options().dtype(at::kLong);
  for (int64_t b = 0; b < sequenceLengths.numel(); ++b) {
    const auto start = sequenceOffsets[b].item<int64_t>();
    const auto end = sequenceOffsets[b + 1].item<int64_t>();
    const auto length = sequenceLengths[b].item<int64_t>();
    auto high = length;
    if (numTargets.has_value()) {
      high -= (*numTargets)[b].item<int64_t>() * (interleaveTargets ? 2 : 1);
    }
    const auto idx = at::arange(end - start, indexOptions);
    auto pos = high - at::clamp_max(idx, high) + maxContextualSeqLen;
    pos = at::clamp_max(pos, positionEmbeddings.size(0) - 1);
    pos = at::where(idx < maxContextualSeqLen, idx, pos);
    const auto ts = timestamps.select(0, b);
    auto delta =
        (ts.select(0, length - 1) - ts.slice(0, 0, end - start)).to(at::kFloat);
    delta = at::clamp_min(delta, 1e-6) / 60.0;
    delta = timeBucketFunction == "log" ? at::log(delta) : at::sqrt(delta);
    const auto tsIdx = at::clamp(delta.to(at::kLong), 0, 2048);
    outputs.push_back(
        sequenceEmbeddings.slice(0, start, end) +
        (positionEmbeddings.index_select(0, pos) +
         timestampEmbeddings.index_select(0, tsIdx))
            .to(sequenceEmbeddings.scalar_type()));
    positions.push_back(pos.to(at::kInt));
    times.push_back(tsIdx.to(at::kInt));
  }
  return {at::cat(outputs, 0), at::cat(positions, 0), at::cat(times, 0)};
}

TEST(AddTimestampPositionEmbeddingsTest, MatchesPerSequenceReference) {
  const auto floatOptions = at::TensorOptions().dtype(at::kFloat);
  const auto longOptions = at::TensorOptions().dtype(at::kLong);
  at::manual_seed(0);
  for (const bool interleave : {false, true}) {
    for (const std::string bucket : {"sqrt", "log"}) {
      for (const bool withTargets : {false, true}) {
        // Sequence lengths include an empty jagged sequence (length 0 rows)
        // and a sequence shorter than its timestamp row.
        const auto jaggedLengths = at::tensor({3, 0, 5, 1, 4}, longOptions);
        const auto lengths = at::tensor({3, 2, 6, 1, 4}, longOptions);
        const auto offsets = at::cat(
            {at::zeros({1}, longOptions), at::cumsum(jaggedLengths, 0)});
        const auto numRows = offsets[-1].item<int64_t>();
        const auto embeddings = at::randn({numRows, 4}, floatOptions);
        const auto positionEmbeddings = at::randn({8, 4}, floatOptions);
        const auto timestampEmbeddings = at::randn({2049, 4}, floatOptions);
        const auto timestamps =
            at::cumsum(at::randint(0, 100000, {5, 6}, longOptions), 1);
        const std::optional<at::Tensor> targets = withTargets
            ? std::make_optional(at::tensor({1, 0, 1, 0, 1}, longOptions))
            : std::nullopt;

        const auto
            [result, sortedPositions, positionOrder, sortedTimes, timeOrder] =
                addTimestampPositionEmbeddings(
                    embeddings,
                    offsets,
                    positionEmbeddings,
                    timestampEmbeddings,
                    timestamps,
                    lengths,
                    targets,
                    6,
                    1,
                    interleave,
                    bucket);
        const auto [expected, expectedPositions, expectedTimes] =
            referenceTimestampPosition(
                embeddings,
                offsets,
                positionEmbeddings,
                timestampEmbeddings,
                timestamps,
                lengths,
                targets,
                1,
                interleave,
                bucket);

        EXPECT_TRUE(result.equal(expected));
        EXPECT_TRUE(
            sortedPositions.equal(std::get<0>(at::sort(expectedPositions))));
        EXPECT_TRUE(sortedTimes.equal(std::get<0>(at::sort(expectedTimes))));
        EXPECT_TRUE(
            expectedPositions.index_select(0, positionOrder.to(at::kLong))
                .equal(sortedPositions));
        EXPECT_TRUE(expectedTimes.index_select(0, timeOrder.to(at::kLong))
                        .equal(sortedTimes));
      }
    }
  }
}

TEST(WeightedLayerNormTest, FusedPathMatchesPerOpFormula) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  at::manual_seed(0);
  const auto x = at::randn({7, 33}, options);
  const auto weight = at::randn({33}, options);
  const auto bias = at::randn({33}, options);
  const double eps = 1e-5;

  const auto [result, mean, reciprocalStd] = weightedLayerNorm(
      x, weight, bias, eps, std::nullopt, std::nullopt, false);

  const auto expectedMean = x.mean(1);
  const auto centered = x - expectedMean.unsqueeze(1);
  const auto expectedRstd = at::rsqrt((centered * centered).mean(1) + eps);
  const auto expected = centered * expectedRstd.unsqueeze(1) * weight + bias;
  EXPECT_TRUE(at::allclose(result, expected, 1e-5, 1e-5));
  EXPECT_TRUE(at::allclose(mean, expectedMean, 1e-5, 1e-5));
  EXPECT_TRUE(at::allclose(reciprocalStd, expectedRstd, 1e-5, 1e-5));
  EXPECT_EQ(mean.sizes(), at::IntArrayRef({7}));
  EXPECT_EQ(reciprocalStd.sizes(), at::IntArrayRef({7}));
}

TEST(Split2DJaggedTest, ReversesConcatenationWithRightPrefix) {
  const auto options = at::TensorOptions().dtype(at::kLong);
  const auto values =
      at::tensor({1, 10, 11, 2, 3, 4, 20, 5}, options).reshape({8, 1});
  const auto offsetsA = at::tensor({0, 2, 3}, options);
  const auto offsetsB = at::tensor({0, 3, 5}, options);

  const auto [valuesA, valuesB] =
      split2DJagged(values, 5, offsetsA, offsetsB, 3, 5, false, false, 0, 1, 2);

  EXPECT_TRUE(valuesA.equal(at::tensor({10, 11, 20}, options).reshape({3, 1})));
  EXPECT_TRUE(
      valuesB.equal(at::tensor({1, 2, 3, 4, 5}, options).reshape({5, 1})));
}

TEST(Fp8RowwiseAddMmTest, DequantizesRowsBeforeMatrixMultiplication) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  const auto a = at::tensor({1.0, 2.0}, options).reshape({1, 2});
  const auto b = at::tensor({3.0, 4.0, 5.0, 6.0}, options).reshape({2, 2});
  const auto aScale = at::tensor({2.0}, options);
  const auto bScale = at::tensor({3.0, 4.0}, options);
  const auto bias = at::tensor({1.0, 2.0}, options);

  const auto result = fp8RowwiseAddMm(
      a, b, aScale, bScale, bias, true, false, at::kFloat, true, true);

  EXPECT_TRUE(result.equal(at::tensor({67.0, 138.0}, options).reshape({1, 2})));
}

TEST(LayerNormMulQuantizedTest, ConcatenatesInputsAndNormalizedProduct) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  const auto x = at::tensor({1.0, 3.0}, options).reshape({1, 2});
  const auto u = at::tensor({2.0, 4.0}, options).reshape({1, 2});
  const auto weight = at::ones({2}, options);
  const auto bias = at::zeros({2}, options);

  const auto [output, mean, reciprocalStd, scale, quantized] =
      layerNormMulQuantized(
          x,
          u,
          weight,
          bias,
          0.0,
          0.0,
          false,
          false,
          true,
          true,
          "none",
          0,
          true,
          2);

  EXPECT_TRUE(output.equal(
      at::tensor({2.0, 4.0, 1.0, 3.0, -2.0, 4.0}, options).reshape({1, 6})));
  EXPECT_TRUE(mean.equal(at::tensor({2.0}, options)));
  EXPECT_TRUE(reciprocalStd.equal(at::tensor({1.0}, options)));
  EXPECT_EQ(scale.numel(), 1);
  EXPECT_EQ(quantized.sizes(), output.sizes());
}

TEST(RaggedAttentionTest, ReturnsJaggedOutputForSiluAttention) {
  const auto options = at::TensorOptions().dtype(at::kFloat);
  const auto query = at::zeros({2, 1, 1}, options);
  const auto key = at::zeros({2, 1, 1}, options);
  const auto value = at::tensor({2.0, 3.0}, options).reshape({2, 1, 1});
  const auto offsets = at::tensor({0, 2}, at::TensorOptions().dtype(at::kLong));

  const auto [output, auxiliary] = raggedAttention(
      2,
      1.0,
      query,
      key,
      value,
      offsets,
      "lower_triangular",
      std::nullopt,
      std::nullopt,
      0,
      0,
      0,
      0);

  EXPECT_TRUE(output.equal(at::zeros_like(value)));
  EXPECT_EQ(auxiliary.numel(), 1);
}

} // namespace
} // namespace facebook::recir
