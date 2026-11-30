#include "SPECK2D_FLT.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdio>
#include <iostream>

namespace {

TEST(SPECK2D_FLT, PointwiseBoundAfterFloatRounding)
{
  constexpr size_t side = 32;
  const sperr::dims_type dims = {side, side, 1};
  // Above 2^16 the distance between neighboring floats is 1/128.
  // A 0.007 error budget therefore requires exact recovery after casting.
  constexpr double tolerance = 0.007;
  std::vector<float> input(side * side);
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = 65536.0f + static_cast<float>((i * 37 + i / side * 17) % 193) / 128.0f;

  sperr::SPECK2D_FLT encoder;
  encoder.set_dims(dims);
  encoder.set_tolerance(tolerance);
  encoder.copy_data(input.data(), input.size());
  ASSERT_EQ(encoder.compress(), sperr::RTNType::Good);
  sperr::vec8_type stream;
  encoder.append_encoded_bitstream(stream);

  sperr::SPECK2D_FLT decoder;
  decoder.set_dims(dims);
  ASSERT_EQ(decoder.use_bitstream(stream.data(), stream.size()), sperr::RTNType::Good);
  ASSERT_EQ(decoder.decompress(), sperr::RTNType::Good);
  const auto& values = decoder.view_decoded_data();
  ASSERT_EQ(values.size(), input.size());
  for (size_t i = 0; i < input.size(); ++i)
    EXPECT_EQ(static_cast<float>(values[i]), input[i]);
}


TEST(SPECK2D_FLT, PointwiseBoundAfterDoubleRounding)
{
  constexpr size_t side = 32;
  const sperr::dims_type dims = {side, side, 1};
  // Nearby values above 1.0 are one double ULP apart.
  constexpr double tolerance = 1.9e-16;
  std::vector<double> input(side * side);
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = 1.0 + static_cast<double>((i * 37 + i / side * 17) % 193) * 0x1p-52;

  sperr::SPECK2D_FLT encoder;
  encoder.set_dims(dims);
  encoder.set_tolerance(tolerance);
  encoder.copy_data(input.data(), input.size());
  ASSERT_EQ(encoder.compress(), sperr::RTNType::Good);
  sperr::vec8_type stream;
  encoder.append_encoded_bitstream(stream);

  sperr::SPECK2D_FLT decoder;
  decoder.set_dims(dims);
  ASSERT_EQ(decoder.use_bitstream(stream.data(), stream.size()), sperr::RTNType::Good);
  ASSERT_EQ(decoder.decompress(), sperr::RTNType::Good);
  const auto& values = decoder.view_decoded_data();
  ASSERT_EQ(values.size(), input.size());
  for (size_t i = 0; i < input.size(); ++i)
    EXPECT_EQ(values[i], input[i]);
}


//
// Test a constant data field
//
TEST(SPECK2D_FLT, ConstantField)
{
  const auto dims = sperr::dims_type{12, 13, 1};
  const auto total_vals = dims[0] * dims[1] * dims[2];
  auto input = std::vector<double>(total_vals, 4.332);
  auto tmp = input;

  auto encoder = sperr::SPECK2D_FLT();
  encoder.set_dims(dims);
  encoder.set_tolerance(1.2e-2);
  encoder.take_data(std::move(tmp));
  auto rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto bitstream = sperr::vec8_type();
  encoder.append_encoded_bitstream(bitstream);
  EXPECT_EQ(bitstream.size(), 17);  // Constant storage to record a constant field.

  auto decoder = sperr::SPECK2D_FLT();
  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto output = decoder.release_decoded_data();
  EXPECT_EQ(input, output);

  // Test specifying PSNR
  encoder.set_dims(dims);
  encoder.set_psnr(89.0);
  tmp = input;
  encoder.take_data(std::move(tmp));
  rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);
  EXPECT_EQ(bitstream.size(), 17);  // Constant storage to record a constant field.

  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  output = decoder.release_decoded_data();
  EXPECT_EQ(input, output);
}

//
// Test integer length using a minimal data set
//
TEST(SPECK2D_FLT, IntegerLen)
{
  auto inputf = sperr::read_whole_file<float>("../test_data/90x90.float");
  const auto dims = sperr::dims_type{90, 90, 1};
  const auto total_vals = inputf.size();
  auto inputd = sperr::vecd_type(total_vals);
  std::copy(inputf.cbegin(), inputf.cend(), inputd.begin());
  double psnr = 40.0;

  // Encode
  auto encoder = sperr::SPECK2D_FLT();
  encoder.set_dims(dims);
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  auto rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto bitstream = sperr::vec8_type();
  encoder.append_encoded_bitstream(bitstream);

  // Decode
  auto decoder = sperr::SPECK2D_FLT();
  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto outputd = decoder.release_decoded_data();
#ifdef PRINT
  auto stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_EQ(encoder.integer_len(), 1);
  EXPECT_EQ(decoder.integer_len(), 1);

  // Test a new PSNR target.
  psnr = 50.0;
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  encoder.compress();
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);
  decoder.use_bitstream(bitstream.data(), bitstream.size());
  decoder.decompress();
  outputd = decoder.release_decoded_data();
#ifdef PRINT
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_EQ(encoder.integer_len(), 2);
  EXPECT_EQ(decoder.integer_len(), 2);

  // Test a new PSNR target.
  psnr = 100.0;
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  encoder.compress();
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);
  decoder.use_bitstream(bitstream.data(), bitstream.size());
  decoder.decompress();
  outputd = decoder.release_decoded_data();
#ifdef PRINT
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_EQ(encoder.integer_len(), 4);
  EXPECT_EQ(decoder.integer_len(), 4);

  // Test a new PSNR target.
  psnr = 190.0;
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  encoder.compress();
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);
  decoder.use_bitstream(bitstream.data(), bitstream.size());
  decoder.decompress();
  outputd = decoder.release_decoded_data();
#ifdef PRINT
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_EQ(encoder.integer_len(), 8);
  EXPECT_EQ(decoder.integer_len(), 8);
}

//
// Test target PWE
//
TEST(SPECK2D_FLT, OutlierCorrection)
{
  auto inputf = sperr::read_whole_file<float>("../test_data/vorticity.512_512");
  const auto dims = sperr::dims_type{512, 512, 1};
  const auto total_vals = inputf.size();
  auto inputd = sperr::vecd_type(total_vals);
  std::copy(inputf.cbegin(), inputf.cend(), inputd.begin());
  double tol = 1.0e-5;

  // Encode
  auto encoder = sperr::SPECK2D_FLT();
  encoder.set_dims(dims);
  encoder.set_tolerance(tol);
  encoder.copy_data(inputd.data(), total_vals);
  auto rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto bitstream = sperr::vec8_type();
  encoder.append_encoded_bitstream(bitstream);

  // Decode
  auto decoder = sperr::SPECK2D_FLT();
  decoder.set_dims(dims);
  decoder.set_tolerance(tol);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto outputd = decoder.release_decoded_data();
#ifdef PRINT
  auto stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  for (size_t i = 0; i < inputd.size(); i++)
    EXPECT_NEAR(inputd[i], outputd[i], tol);

  //
  // Test a smaller-than-32-bit-epsilon tolerance
  //
  tol = 2.9e-9;
  encoder.set_tolerance(tol);
  encoder.copy_data(inputd.data(), total_vals);
  rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);

  decoder.set_tolerance(tol);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  outputd = decoder.release_decoded_data();
#ifdef PRINT
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  for (size_t i = 0; i < inputd.size(); i++)
    EXPECT_NEAR(inputd[i], outputd[i], tol);

  //
  // Test a big tolerance which essentially produces all zero integer arrays.
  // The compression should still carry on, and tolerance being honored.
  //
  tol = 1e-2;
  encoder.set_tolerance(tol);
  encoder.copy_data(inputd.data(), total_vals);
  rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);

  decoder.set_tolerance(tol);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  outputd = decoder.release_decoded_data();
#ifdef PRINT
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
  std::printf("  -- bitstream size = %lu bytes\n", bitstream.size());
#endif
  for (size_t i = 0; i < inputd.size(); i++)
    EXPECT_NEAR(inputd[i], outputd[i], tol);
}

//
// Test target PSNR
//
TEST(SPECK2D_FLT, TargetPSNR)
{
  auto inputf = sperr::read_whole_file<float>("../test_data/lena512.float");
  const auto dims = sperr::dims_type{512, 512, 1};
  const auto total_vals = inputf.size();
  auto inputd = sperr::vecd_type(total_vals);
  std::copy(inputf.cbegin(), inputf.cend(), inputd.begin());

  // Encode
  auto psnr = 40.0;
  auto encoder = sperr::SPECK2D_FLT();
  encoder.set_dims(dims);
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  auto rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto bitstream = sperr::vec8_type();
  encoder.append_encoded_bitstream(bitstream);

  // Decode
  auto decoder = sperr::SPECK2D_FLT();
  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto outputd = decoder.release_decoded_data();
  auto stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
#ifdef PRINT
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_GT(stats[2], psnr);

  // Test a higher PSNR
  //
  psnr = 100.0;
  encoder.set_dims(dims);
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);

  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  outputd = decoder.release_decoded_data();
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
#ifdef PRINT
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_GT(stats[2], psnr - 0.16);  // An example of not exactly reaching the target PSNR.

  // Test a higher PSNR
  //
  psnr = 130.0;
  encoder.set_dims(dims);
  encoder.set_psnr(psnr);
  encoder.copy_data(inputd.data(), total_vals);
  rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);

  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  outputd = decoder.release_decoded_data();
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
#ifdef PRINT
  std::printf("bpp = %.2f, PSNR = %.2f\n", 8.0 * bitstream.size() / total_vals, stats[2]);
#endif
  EXPECT_GT(stats[2], psnr - 0.16);  // Another example of not exactly reaching the target PSNR.
}

TEST(SPECK2D_FLT, TargetBPP)
{
  auto inputf = sperr::read_whole_file<float>("../test_data/vorticity.512_512");
  ASSERT_EQ(inputf.size(), 512 * 512);
  const auto dims = sperr::dims_type{512, 512, 1};
  const auto total_vals = inputf.size();
  auto inputd = sperr::vecd_type(total_vals);
  std::copy(inputf.cbegin(), inputf.cend(), inputd.begin());

  // Encode
  auto bpp = 4.0;
  auto encoder = sperr::SPECK2D_FLT();
  encoder.set_dims(dims);
  encoder.set_bitrate(bpp);
  encoder.copy_data(inputd.data(), total_vals);
  auto rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto bitstream = sperr::vec8_type();
  encoder.append_encoded_bitstream(bitstream);

  // Decode
  auto decoder = sperr::SPECK2D_FLT();
  decoder.set_dims(dims);
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  auto outputd = decoder.release_decoded_data();
  auto stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
#ifdef PRINT
  std::printf("bpp = %.2f, PSNR = %.4f, PWE = %.4e\n", 8.0 * bitstream.size() / total_vals,
              stats[2], stats[1]);
#endif
  EXPECT_GT(stats[2], 71.43);
  EXPECT_LT(stats[1], 2.048e-06);

  // Test a another bitrate
  //
  bpp = 2.0;
  encoder.set_bitrate(bpp);
  encoder.copy_data(inputd.data(), total_vals);
  rtn = encoder.compress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  bitstream.clear();
  encoder.append_encoded_bitstream(bitstream);

  // Decode
  rtn = decoder.use_bitstream(bitstream.data(), bitstream.size());
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  rtn = decoder.decompress();
  ASSERT_EQ(rtn, sperr::RTNType::Good);
  outputd = decoder.release_decoded_data();
  stats = sperr::calc_stats(inputd.data(), outputd.data(), total_vals);
#ifdef PRINT
  std::printf("bpp = %.2f, PSNR = %.4f, PWE = %.4e\n", 8.0 * bitstream.size() / total_vals,
              stats[2], stats[1]);
#endif
  EXPECT_GT(stats[2], 59.6859);
  EXPECT_LT(stats[1], 8.173e-06);
}

}  // namespace
