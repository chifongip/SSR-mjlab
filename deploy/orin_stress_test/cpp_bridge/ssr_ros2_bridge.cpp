// Standalone 100% read-only ROS 2 (rclcpp + aimdk_msgs) + pybind11 bridge for
// AgiBot X2 Ultra head-camera SSR policy 50 Hz stress testing and deployment prep.
//
// Design invariants:
//   - Zero ROS 2 publishers anywhere in this translation unit.
//   - Dedicated rclcpp::Context and background std::thread completely outside Python GIL.
//   - Zero-copy ConstSharedPtr swap in the depth callback (< 1 us lock hold).
//   - On-demand C++ -O3 Masked-Valid depth preprocessing (exact parity with ssr_mjlab.sim2sim.depth).
//   - Pure Python Buffer Protocol / py::bytes data transfer (zero NumPy C-API / _ARRAY_API dependency,
//     safe across NumPy 1.x / 2.x and all pybind11 versions).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <aimdk_msgs/msg/joint_state_array.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace ssr_bridge {

constexpr int kNumActions = 21;
constexpr int kDefaultTargetSize = 36;

// Exact canonical 21-DoF ordering from ssr_mjlab.robots.x2_ultra.config.CANONICAL_JOINT_NAMES
static const std::array<std::string, kNumActions> kCanonicalJointNames = {{
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "waist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
}};

// Exact HOME_KEYFRAME default positions from ssr_mjlab.robots.x2_ultra.config.DEFAULT_JOINT_POS
static const std::array<float, kNumActions> kDefaultJointPos = {{
    -0.1f, 0.0f, 0.0f, 0.3f, -0.2f, 0.0f,
    -0.1f, 0.0f, 0.0f, 0.3f, -0.2f, 0.0f,
    0.0f,
    0.35f, -0.1f, 0.0f, -0.87f,
    0.35f, 0.1f, 0.0f, -0.87f,
}};

static std::string to_upper_ascii(const std::string& s) {
  std::string out = s;
  for (char& ch : out) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return out;
}

static inline uint16_t read_u16(const uint8_t* ptr, bool big_endian) {
  uint16_t v = 0;
  if (!big_endian) {
    std::memcpy(&v, ptr, sizeof(uint16_t));
  } else {
    v = static_cast<uint16_t>((static_cast<uint16_t>(ptr[0]) << 8) |
                              static_cast<uint16_t>(ptr[1]));
  }
  return v;
}

static inline float read_f32(const uint8_t* ptr, bool big_endian) {
  uint32_t bits = 0;
  if (!big_endian) {
    std::memcpy(&bits, ptr, sizeof(uint32_t));
  } else {
    bits = (static_cast<uint32_t>(ptr[0]) << 24) |
           (static_cast<uint32_t>(ptr[1]) << 16) |
           (static_cast<uint32_t>(ptr[2]) << 8) |
           static_cast<uint32_t>(ptr[3]);
  }
  float val = 0.0f;
  std::memcpy(&val, &bits, sizeof(float));
  return val;
}

struct DepthPreprocessResult {
  std::vector<float> norm;  // target_size * target_size float32 in [0, 1]
  float zero_invalid_ratio = 1.0f;
  float valid_min_m = 3.0f;
  float top_mean_m = 3.0f;
  float bottom_mean_m = 3.0f;
};

// 1D separable resample matching PILImage.Resampling.BOX (when downsampling)
// or PILImage.Resampling.BILINEAR (when upsampling).
static void resample_1d_rows(
    const std::vector<float>& src,
    int src_h,
    int src_w,
    int dst_w,
    bool use_box,
    std::vector<float>& dst) {
  dst.assign(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w), 0.0f);
  if (src_w == dst_w) {
    dst = src;
    return;
  }
  const double scale = static_cast<double>(src_w) / static_cast<double>(dst_w);
  for (int x = 0; x < dst_w; ++x) {
    if (use_box && scale > 1.0) {
      // Exact PILImage.Resampling.BOX kernel: uniform weight for pixel centers in (lo, hi]
      const double center = (static_cast<double>(x) + 0.5) * scale;
      const double support = 0.5 * scale;
      const int k_min = std::max(0, static_cast<int>(std::floor(center - support)) - 1);
      const int k_max = std::min(src_w - 1, static_cast<int>(std::ceil(center + support)) + 1);
      int first_k = -1;
      int last_k = -1;
      for (int k = k_min; k <= k_max; ++k) {
        const double d = (static_cast<double>(k) + 0.5 - center) / scale;
        if (d > -0.5 && d <= 0.5) {
          if (first_k < 0) {
            first_k = k;
          }
          last_k = k;
        }
      }
      const int count = (first_k >= 0) ? (last_k - first_k + 1) : 0;
      const double inv_cnt = count > 0 ? (1.0 / static_cast<double>(count)) : 0.0;
      for (int y = 0; y < src_h; ++y) {
        const float* row = &src[static_cast<size_t>(y) * static_cast<size_t>(src_w)];
        double acc = 0.0;
        for (int k = first_k; k <= last_k && count > 0; ++k) {
          acc += static_cast<double>(row[k]);
        }
        dst[static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)] =
            static_cast<float>(acc * inv_cnt);
      }
    } else {
      const double center = (static_cast<double>(x) + 0.5) * scale - 0.5;
      const double clamped = std::max(0.0, std::min(static_cast<double>(src_w - 1), center));
      const int k0 = static_cast<int>(std::floor(clamped));
      const int k1 = std::min(src_w - 1, k0 + 1);
      const float alpha = static_cast<float>(clamped - static_cast<double>(k0));
      const float w0 = 1.0f - alpha;
      for (int y = 0; y < src_h; ++y) {
        const float* row = &src[static_cast<size_t>(y) * static_cast<size_t>(src_w)];
        dst[static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)] =
            row[k0] * w0 + row[k1] * alpha;
      }
    }
  }
}

static void resample_1d_cols(
    const std::vector<float>& src,
    int src_h,
    int dst_w,
    int dst_h,
    bool use_box,
    std::vector<float>& dst) {
  dst.assign(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w), 0.0f);
  if (src_h == dst_h) {
    dst = src;
    return;
  }
  const double scale = static_cast<double>(src_h) / static_cast<double>(dst_h);
  for (int y = 0; y < dst_h; ++y) {
    float* out_row = &dst[static_cast<size_t>(y) * static_cast<size_t>(dst_w)];
    if (use_box && scale > 1.0) {
      const double center = (static_cast<double>(y) + 0.5) * scale;
      const double support = 0.5 * scale;
      const int k_min = std::max(0, static_cast<int>(std::floor(center - support)) - 1);
      const int k_max = std::min(src_h - 1, static_cast<int>(std::ceil(center + support)) + 1);
      int first_k = -1;
      int last_k = -1;
      for (int k = k_min; k <= k_max; ++k) {
        const double d = (static_cast<double>(k) + 0.5 - center) / scale;
        if (d > -0.5 && d <= 0.5) {
          if (first_k < 0) {
            first_k = k;
          }
          last_k = k;
        }
      }
      const int count = (first_k >= 0) ? (last_k - first_k + 1) : 0;
      const double inv_cnt = count > 0 ? (1.0 / static_cast<double>(count)) : 0.0;
      for (int x = 0; x < dst_w; ++x) {
        double acc = 0.0;
        for (int k = first_k; k <= last_k && count > 0; ++k) {
          acc += static_cast<double>(
              src[static_cast<size_t>(k) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)]);
        }
        out_row[x] = static_cast<float>(acc * inv_cnt);
      }
    } else {
      const double center = (static_cast<double>(y) + 0.5) * scale - 0.5;
      const double clamped = std::max(0.0, std::min(static_cast<double>(src_h - 1), center));
      const int k0 = static_cast<int>(std::floor(clamped));
      const int k1 = std::min(src_h - 1, k0 + 1);
      const float alpha = static_cast<float>(clamped - static_cast<double>(k0));
      const float w0 = 1.0f - alpha;
      const float* row0 = &src[static_cast<size_t>(k0) * static_cast<size_t>(dst_w)];
      const float* row1 = &src[static_cast<size_t>(k1) * static_cast<size_t>(dst_w)];
      for (int x = 0; x < dst_w; ++x) {
        out_row[x] = row0[x] * w0 + row1[x] * alpha;
      }
    }
  }
}

static void finalize_depth_metrics(
    const std::vector<float>& depth_m,
    const std::vector<uint8_t>& has_valid,
    int target_size,
    float near_clip,
    float far_clip,
    DepthPreprocessResult& res) {
  const size_t n = static_cast<size_t>(target_size) * static_cast<size_t>(target_size);
  res.norm.resize(n);
  const float denom = std::max(far_clip - near_clip, 1e-6f);
  const float inv_denom = 1.0f / denom;

  size_t invalid_cnt = 0;
  float min_valid = far_clip;
  bool any_valid = false;

  for (size_t i = 0; i < n; ++i) {
    float d = depth_m[i];
    if (!std::isfinite(d) || d <= 0.0f) {
      d = far_clip;
    }
    d = std::max(near_clip, std::min(far_clip, d));
    res.norm[i] = (d - near_clip) * inv_denom;
    if (has_valid[i]) {
      any_valid = true;
      if (d < min_valid) {
        min_valid = d;
      }
    } else {
      invalid_cnt += 1;
    }
  }

  res.zero_invalid_ratio = n > 0 ? static_cast<float>(invalid_cnt) / static_cast<float>(n) : 1.0f;
  res.valid_min_m = any_valid ? min_valid : far_clip;

  const int band_rows = std::min(6, target_size);
  double top_sum = 0.0;
  double bot_sum = 0.0;
  const int top_n = band_rows * target_size;
  for (int r = 0; r < band_rows; ++r) {
    for (int c = 0; c < target_size; ++c) {
      top_sum += static_cast<double>(
          depth_m[static_cast<size_t>(r) * static_cast<size_t>(target_size) +
                  static_cast<size_t>(c)]);
      const int br = target_size - 1 - r;
      bot_sum += static_cast<double>(
          depth_m[static_cast<size_t>(br) * static_cast<size_t>(target_size) +
                  static_cast<size_t>(c)]);
    }
  }
  res.top_mean_m = top_n > 0 ? static_cast<float>(top_sum / static_cast<double>(top_n)) : far_clip;
  res.bottom_mean_m =
      top_n > 0 ? static_cast<float>(bot_sum / static_cast<double>(top_n)) : far_clip;
}

// Exact C++ Masked-Valid depth preprocessing matching ssr_mjlab.sim2sim.depth.preprocess_depth_image
static DepthPreprocessResult preprocess_depth_core(
    const uint8_t* raw_data,
    size_t raw_size,
    int height,
    int width,
    int step,
    const std::string& encoding,
    bool is_bigendian,
    int target_size,
    float near_clip,
    float far_clip,
    bool rotate_180) {
  if (height <= 0 || width <= 0 || target_size <= 0) {
    throw std::invalid_argument("Invalid depth dimensions or target_size");
  }
  const std::string enc = to_upper_ascii(encoding);
  const bool is_u16 = (enc == "16UC1");
  const bool is_f32 = (enc == "32FC1");
  if (!is_u16 && !is_f32) {
    throw std::invalid_argument("Unsupported depth encoding: " + encoding +
                                " (expected 16UC1 or 32FC1)");
  }
  const int itemsize = is_u16 ? 2 : 4;
  const int eff_step = step > 0 ? step : width * itemsize;
  if (eff_step < width * itemsize) {
    throw std::invalid_argument("Depth image step smaller than width * itemsize");
  }
  if (raw_size < static_cast<size_t>(height) * static_cast<size_t>(eff_step)) {
    throw std::invalid_argument("Depth image buffer too short for height * step");
  }

  // Horizontal center-crop after optional 180-deg rotation:
  // If w > h: rotated image keeps cols [x0, x0 + h), which come from raw cols [w - x0 - h, w - x0).
  const int cw = (width > height) ? height : width;
  const int ch = height;
  const int x0 = (width > height) ? ((width - height) / 2) : 0;
  const int src_x0 = rotate_180 ? (width - x0 - cw) : x0;

  DepthPreprocessResult res;
  const size_t out_n = static_cast<size_t>(target_size) * static_cast<size_t>(target_size);
  std::vector<float> depth_out(out_n, far_clip);
  std::vector<uint8_t> has_valid(out_n, 0);

  // Fast path: exact integer block pooling (covers 640x360 -> 360x360 -> 36x36, 1280x720, 64x36, 36x36).
  if (ch % target_size == 0 && cw % target_size == 0) {
    const int bh = ch / target_size;
    const int bw = cw / target_size;

    const float near_mm_f = near_clip * 1000.0f;
    const float far_mm_f = far_clip * 1000.0f;
    const bool exact_u16_mm = is_u16 && !is_bigendian && near_mm_f >= 1.0f &&
                              far_mm_f <= 65535.0f &&
                              std::fabs(near_mm_f - std::round(near_mm_f)) < 1e-4f &&
                              std::fabs(far_mm_f - std::round(far_mm_f)) < 1e-4f &&
                              static_cast<uint64_t>(bh) * static_cast<uint64_t>(bw) *
                                      static_cast<uint64_t>(std::round(far_mm_f)) <
                                  static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

    if (exact_u16_mm) {
      const uint16_t near_mm = static_cast<uint16_t>(std::lround(near_mm_f));
      const uint16_t far_mm = static_cast<uint16_t>(std::lround(far_mm_f));
      std::vector<uint32_t> block_sum(static_cast<size_t>(target_size));
      std::vector<uint32_t> block_cnt(static_cast<size_t>(target_size));

      for (int by = 0; by < target_size; ++by) {
        std::fill(block_sum.begin(), block_sum.end(), 0U);
        std::fill(block_cnt.begin(), block_cnt.end(), 0U);
        const int base_row = by * bh;
        for (int ry = 0; ry < bh; ++ry) {
          const uint8_t* row_bytes =
              raw_data + static_cast<size_t>(base_row + ry) * static_cast<size_t>(eff_step) +
              static_cast<size_t>(src_x0) * 2U;
          for (int bx = 0; bx < target_size; ++bx) {
            const uint8_t* p = row_bytes + static_cast<size_t>(bx * bw) * 2U;
            uint32_t s = 0;
            uint32_t c = 0;
            for (int rx = 0; rx < bw; ++rx) {
              uint16_t v = 0;
              std::memcpy(&v, p + static_cast<size_t>(rx) * 2U, sizeof(uint16_t));
              if (v > 0U) {
                uint16_t clamped = v < near_mm ? near_mm : (v > far_mm ? far_mm : v);
                s += static_cast<uint32_t>(clamped);
                c += 1U;
              }
            }
            block_sum[static_cast<size_t>(bx)] += s;
            block_cnt[static_cast<size_t>(bx)] += c;
          }
        }
        const int oy = rotate_180 ? (target_size - 1 - by) : by;
        for (int bx = 0; bx < target_size; ++bx) {
          const int ox = rotate_180 ? (target_size - 1 - bx) : bx;
          const size_t idx =
              static_cast<size_t>(oy) * static_cast<size_t>(target_size) + static_cast<size_t>(ox);
          const uint32_t cnt = block_cnt[static_cast<size_t>(bx)];
          if (cnt > 0U) {
            depth_out[idx] =
                (static_cast<float>(block_sum[static_cast<size_t>(bx)]) * 1e-3f) /
                static_cast<float>(cnt);
            has_valid[idx] = 1;
          } else {
            depth_out[idx] = far_clip;
            has_valid[idx] = 0;
          }
        }
      }
    } else {
      std::vector<double> block_sum(static_cast<size_t>(target_size));
      std::vector<uint32_t> block_cnt(static_cast<size_t>(target_size));
      for (int by = 0; by < target_size; ++by) {
        std::fill(block_sum.begin(), block_sum.end(), 0.0);
        std::fill(block_cnt.begin(), block_cnt.end(), 0U);
        const int base_row = by * bh;
        for (int ry = 0; ry < bh; ++ry) {
          const uint8_t* row_bytes =
              raw_data + static_cast<size_t>(base_row + ry) * static_cast<size_t>(eff_step) +
              static_cast<size_t>(src_x0) * static_cast<size_t>(itemsize);
          for (int bx = 0; bx < target_size; ++bx) {
            const uint8_t* p =
                row_bytes + static_cast<size_t>(bx * bw) * static_cast<size_t>(itemsize);
            double s = 0.0;
            uint32_t c = 0;
            for (int rx = 0; rx < bw; ++rx) {
              const uint8_t* px = p + static_cast<size_t>(rx) * static_cast<size_t>(itemsize);
              const float d = is_u16 ? (static_cast<float>(read_u16(px, is_bigendian)) * 1e-3f)
                                     : read_f32(px, is_bigendian);
              if (std::isfinite(d) && d > 0.0f) {
                const float clamped = std::max(near_clip, std::min(far_clip, d));
                s += static_cast<double>(clamped);
                c += 1U;
              }
            }
            block_sum[static_cast<size_t>(bx)] += s;
            block_cnt[static_cast<size_t>(bx)] += c;
          }
        }
        const int oy = rotate_180 ? (target_size - 1 - by) : by;
        for (int bx = 0; bx < target_size; ++bx) {
          const int ox = rotate_180 ? (target_size - 1 - bx) : bx;
          const size_t idx =
              static_cast<size_t>(oy) * static_cast<size_t>(target_size) + static_cast<size_t>(ox);
          const uint32_t cnt = block_cnt[static_cast<size_t>(bx)];
          if (cnt > 0U) {
            depth_out[idx] = static_cast<float>(
                block_sum[static_cast<size_t>(bx)] / static_cast<double>(cnt));
            has_valid[idx] = 1;
          } else {
            depth_out[idx] = far_clip;
            has_valid[idx] = 0;
          }
        }
      }
    }

    finalize_depth_metrics(depth_out, has_valid, target_size, near_clip, far_clip, res);
    return res;
  }

  // General fallback for non-divisible resolutions (matches PIL BOX / BILINEAR masked pooling).
  const size_t crop_n = static_cast<size_t>(ch) * static_cast<size_t>(cw);
  std::vector<float> crop_depth(crop_n, 0.0f);
  std::vector<float> crop_valid(crop_n, 0.0f);

  for (int r = 0; r < ch; ++r) {
    const int sr = rotate_180 ? (height - 1 - r) : r;
    const uint8_t* row_bytes = raw_data + static_cast<size_t>(sr) * static_cast<size_t>(eff_step);
    for (int c = 0; c < cw; ++c) {
      const int sc = rotate_180 ? (width - 1 - (x0 + c)) : (x0 + c);
      const uint8_t* px = row_bytes + static_cast<size_t>(sc) * static_cast<size_t>(itemsize);
      const float d = is_u16 ? (static_cast<float>(read_u16(px, is_bigendian)) * 1e-3f)
                             : read_f32(px, is_bigendian);
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cw) + static_cast<size_t>(c);
      if (std::isfinite(d) && d > 0.0f) {
        crop_depth[idx] = std::max(near_clip, std::min(far_clip, d));
        crop_valid[idx] = 1.0f;
      }
    }
  }

  const bool use_box = (ch > target_size || cw > target_size);
  std::vector<float> tmp_d, tmp_v, d_sum, v_wt;
  resample_1d_rows(crop_depth, ch, cw, target_size, use_box, tmp_d);
  resample_1d_cols(tmp_d, ch, target_size, target_size, use_box, d_sum);
  resample_1d_rows(crop_valid, ch, cw, target_size, use_box, tmp_v);
  resample_1d_cols(tmp_v, ch, target_size, target_size, use_box, v_wt);

  for (size_t i = 0; i < out_n; ++i) {
    if (v_wt[i] > 1e-6f) {
      depth_out[i] = d_sum[i] / v_wt[i];
      has_valid[i] = 1;
    } else {
      depth_out[i] = far_clip;
      has_valid[i] = 0;
    }
  }

  finalize_depth_metrics(depth_out, has_valid, target_size, near_clip, far_clip, res);
  return res;
}

static std::string reliability_to_string(rclcpp::ReliabilityPolicy p) {
  switch (p) {
    case rclcpp::ReliabilityPolicy::Reliable:
      return "RELIABLE";
    case rclcpp::ReliabilityPolicy::BestEffort:
      return "BEST_EFFORT";
    case rclcpp::ReliabilityPolicy::SystemDefault:
      return "SYSTEM_DEFAULT";
    default:
      return "UNKNOWN";
  }
}

static std::string durability_to_string(rclcpp::DurabilityPolicy p) {
  switch (p) {
    case rclcpp::DurabilityPolicy::TransientLocal:
      return "TRANSIENT_LOCAL";
    case rclcpp::DurabilityPolicy::Volatile:
      return "VOLATILE";
    case rclcpp::DurabilityPolicy::SystemDefault:
      return "SYSTEM_DEFAULT";
    default:
      return "UNKNOWN";
  }
}

struct BridgeConfig {
  std::string node_name = "ssr_head_stress_bridge";
  std::string depth_topic = "/aima/hal/sensor/rgbd_head_front/depth_image";
  std::string imu_topic = "/aima/hal/imu/torso/state";
  std::string leg_topic = "/aima/hal/joint/leg/state";
  std::string waist_topic = "/aima/hal/joint/waist/state";
  std::string arm_topic = "/aima/hal/joint/arm/state";
  std::string head_topic = "/aima/hal/joint/head/state";
  int target_size = kDefaultTargetSize;
  float near_clip = 0.1f;
  float far_clip = 3.0f;
  bool rotate_depth_180 = true;
  int domain_id = -1;  // < 0 inherits active ROS_DOMAIN_ID / DDS environment untouched
};

class SsrRos2ShadowBridge {
 public:
  explicit SsrRos2ShadowBridge(const BridgeConfig& cfg) : cfg_(cfg) {
    for (int i = 0; i < kNumActions; ++i) {
      joint_name_to_idx_[kCanonicalJointNames[static_cast<size_t>(i)]] = i;
    }
    q_measured_ = kDefaultJointPos;
    dq_measured_.fill(0.0f);
    base_quat_wxyz_ = {{1.0f, 0.0f, 0.0f, 0.0f}};
    base_ang_vel_ = {{0.0f, 0.0f, 0.0f}};
    cached_depth_norm_.assign(
        static_cast<size_t>(cfg_.target_size) * static_cast<size_t>(cfg_.target_size), 1.0f);
  }

  ~SsrRos2ShadowBridge() { stop(); }

  void start() {
    if (running_.load()) {
      return;
    }
    context_ = std::make_shared<rclcpp::Context>();
    rclcpp::InitOptions init_opts;
    if (cfg_.domain_id >= 0) {
      init_opts.set_domain_id(static_cast<size_t>(cfg_.domain_id));
    }
    context_->init(0, nullptr, init_opts);

    rclcpp::NodeOptions node_opts;
    node_opts.context(context_);
    node_ = std::make_shared<rclcpp::Node>(cfg_.node_name, node_opts);

    auto qos = rclcpp::SensorDataQoS().keep_last(1);

    depth_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(
        cfg_.depth_topic,
        qos,
        [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) { on_depth(msg); });

    imu_sub_ = node_->create_subscription<sensor_msgs::msg::Imu>(
        cfg_.imu_topic,
        qos,
        [this](const sensor_msgs::msg::Imu::ConstSharedPtr msg) { on_imu(msg); });

    leg_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.leg_topic,
        qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) {
          on_joint_state(0, msg);
        });

    waist_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.waist_topic,
        qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) {
          on_joint_state(1, msg);
        });

    arm_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.arm_topic,
        qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) {
          on_joint_state(2, msg);
        });

    if (!cfg_.head_topic.empty()) {
      head_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
          cfg_.head_topic,
          qos,
          [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) {
            on_head_state(msg);
          });
    }

    rclcpp::ExecutorOptions exec_opts;
    exec_opts.context = context_;
    executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>(exec_opts);
    executor_->add_node(node_);

    running_.store(true);
    spin_thread_ = std::thread([this]() {
      try {
        executor_->spin();
      } catch (...) {
        // Exit cleanly on shutdown
      }
      running_.store(false);
    });
  }

  void stop() {
    const bool was_running = running_.exchange(false);
    if (executor_) {
      executor_->cancel();
    }
    if (context_ && context_->is_valid()) {
      try {
        context_->shutdown("ssr_ros2_bridge stop");
      } catch (...) {
      }
    }
    if (spin_thread_.joinable()) {
      spin_thread_.join();
    }
    if (executor_ && node_) {
      try {
        executor_->remove_node(node_);
      } catch (...) {
      }
    }
    depth_sub_.reset();
    imu_sub_.reset();
    leg_sub_.reset();
    waist_sub_.reset();
    arm_sub_.reset();
    head_sub_.reset();
    executor_.reset();
    node_.reset();
    context_.reset();
    (void)was_running;
  }

  bool is_running() const { return running_.load(); }

  void reset_stats() {
    {
      std::lock_guard<std::mutex> lock(proprio_mutex_);
      imu_rx_count_ = 0;
      leg_rx_count_ = 0;
      waist_rx_count_ = 0;
      arm_rx_count_ = 0;
      head_rx_count_ = 0;
      head_yaw_max_abs_rad_ = std::fabs(head_yaw_rad_);
      head_pitch_max_abs_rad_ = std::fabs(head_pitch_rad_);
    }
    {
      std::lock_guard<std::mutex> lock(depth_mutex_);
      depth_rx_count_ = 0;
      depth_decode_errors_ = 0;
    }
  }

  py::dict audit_topics() {
    if (!node_) {
      throw std::runtime_error("Bridge is not started");
    }

    struct TopicEntry {
      std::string key;
      std::string topic;
      uint64_t rx_count;
    };

    uint64_t c_depth = 0, c_imu = 0, c_leg = 0, c_waist = 0, c_arm = 0, c_head = 0;
    uint32_t seen_mask = 0;
    std::vector<std::string> unknown_names;
    {
      std::lock_guard<std::mutex> lock(proprio_mutex_);
      c_imu = imu_rx_count_;
      c_leg = leg_rx_count_;
      c_waist = waist_rx_count_;
      c_arm = arm_rx_count_;
      c_head = head_rx_count_;
      seen_mask = seen_canonical_mask_;
      unknown_names.assign(unknown_joint_names_.begin(), unknown_joint_names_.end());
      std::sort(unknown_names.begin(), unknown_names.end());
    }
    {
      std::lock_guard<std::mutex> lock(depth_mutex_);
      c_depth = depth_rx_count_;
    }

    const std::vector<TopicEntry> entries = {
        {"depth_image", cfg_.depth_topic, c_depth},
        {"imu_state", cfg_.imu_topic, c_imu},
        {"leg_state", cfg_.leg_topic, c_leg},
        {"waist_state", cfg_.waist_topic, c_waist},
        {"arm_state", cfg_.arm_topic, c_arm},
        {"head_state", cfg_.head_topic, c_head},
    };

    py::dict topics_out;
    for (const auto& entry : entries) {
      py::dict info_dict;
      info_dict["topic"] = entry.topic;
      info_dict["rx_count"] = entry.rx_count;
      py::list pub_list;
      if (!entry.topic.empty()) {
        std::vector<rclcpp::TopicEndpointInfo> pubs;
        {
          py::gil_scoped_release release;
          pubs = node_->get_publishers_info_by_topic(entry.topic);
        }
        info_dict["publisher_count"] = pubs.size();
        for (const auto& ep : pubs) {
          py::dict pd;
          pd["node_name"] = ep.node_name();
          pd["node_namespace"] = ep.node_namespace();
          pd["topic_type"] = ep.topic_type();
          pd["reliability"] = reliability_to_string(ep.qos_profile().reliability());
          pd["durability"] = durability_to_string(ep.qos_profile().durability());
          pub_list.append(std::move(pd));
        }
      } else {
        info_dict["publisher_count"] = 0;
      }
      info_dict["publishers"] = std::move(pub_list);
      topics_out[py::str(entry.key)] = std::move(info_dict);
    }

    py::list seen_list;
    py::list missing_list;
    for (int i = 0; i < kNumActions; ++i) {
      const std::string& name = kCanonicalJointNames[static_cast<size_t>(i)];
      if ((seen_mask & (1U << static_cast<uint32_t>(i))) != 0U) {
        seen_list.append(name);
      } else {
        missing_list.append(name);
      }
    }

    py::dict out;
    out["topics"] = std::move(topics_out);
    out["seen_canonical_joints"] = std::move(seen_list);
    out["missing_canonical_joints"] = std::move(missing_list);
    out["unknown_joint_names"] = unknown_names;
    return out;
  }

  py::dict snapshot(bool preprocess_depth_in_cpp = true) {
    using SteadyClock = std::chrono::steady_clock;
    const auto t_start = SteadyClock::now();

    // Local snapshot copies populated outside Python GIL.
    bool has_imu = false, has_leg = false, has_waist = false, has_arm = false, has_head = false;
    std::array<float, 4> quat_wxyz = {{1.0f, 0.0f, 0.0f, 0.0f}};
    std::array<float, 3> ang_vel = {{0.0f, 0.0f, 0.0f}};
    std::array<float, kNumActions> q = kDefaultJointPos;
    std::array<float, kNumActions> dq = {};
    uint64_t imu_rx = 0, leg_rx = 0, waist_rx = 0, arm_rx = 0, head_rx = 0;
    double imu_age_ms = std::numeric_limits<double>::quiet_NaN();
    double joint_age_ms = std::numeric_limits<double>::quiet_NaN();
    float head_yaw = 0.0f, head_pitch = 0.0f, head_yaw_max = 0.0f, head_pitch_max = 0.0f;

    sensor_msgs::msg::Image::ConstSharedPtr depth_msg;
    uint64_t depth_seq = 0;
    uint64_t depth_rx = 0;
    uint64_t depth_errs = 0;
    double depth_transport_ms = std::numeric_limits<double>::quiet_NaN();
    double depth_age_ms = std::numeric_limits<double>::quiet_NaN();

    bool depth_was_new = false;
    double cpp_depth_ms = 0.0;
    int depth_w = 0, depth_h = 0, depth_step = 0, depth_bigendian = 0;
    std::string depth_encoding;
    std::string depth_error_msg;

    {
      py::gil_scoped_release release;

      // 1. Copy proprio state
      {
        std::lock_guard<std::mutex> lock(proprio_mutex_);
        has_imu = has_imu_;
        has_leg = has_leg_;
        has_waist = has_waist_;
        has_arm = has_arm_;
        has_head = has_head_;
        quat_wxyz = base_quat_wxyz_;
        ang_vel = base_ang_vel_;
        q = q_measured_;
        dq = dq_measured_;
        imu_rx = imu_rx_count_;
        leg_rx = leg_rx_count_;
        waist_rx = waist_rx_count_;
        arm_rx = arm_rx_count_;
        head_rx = head_rx_count_;
        head_yaw = head_yaw_rad_;
        head_pitch = head_pitch_rad_;
        head_yaw_max = head_yaw_max_abs_rad_;
        head_pitch_max = head_pitch_max_abs_rad_;

        if (has_imu) {
          imu_age_ms =
              std::chrono::duration<double, std::milli>(t_start - imu_recv_steady_).count();
        }
        if (has_leg && has_waist && has_arm) {
          const double a0 =
              std::chrono::duration<double, std::milli>(t_start - area_recv_steady_[0]).count();
          const double a1 =
              std::chrono::duration<double, std::milli>(t_start - area_recv_steady_[1]).count();
          const double a2 =
              std::chrono::duration<double, std::milli>(t_start - area_recv_steady_[2]).count();
          joint_age_ms = std::max(a0, std::max(a1, a2));
        }
      }

      // 2. Grab latest depth pointer (lock held for ~100 ns)
      {
        std::lock_guard<std::mutex> lock(depth_mutex_);
        depth_msg = latest_depth_msg_;
        depth_seq = depth_seq_;
        depth_rx = depth_rx_count_;
        depth_errs = depth_decode_errors_;
        if (depth_msg) {
          depth_transport_ms = latest_depth_transport_ms_;
          depth_age_ms =
              std::chrono::duration<double, std::milli>(t_start - depth_recv_steady_).count();
        }
      }

      // 3. On-demand C++ depth preprocessing outside all locks
      if (depth_msg) {
        depth_w = static_cast<int>(depth_msg->width);
        depth_h = static_cast<int>(depth_msg->height);
        depth_step = static_cast<int>(depth_msg->step);
        depth_bigendian = static_cast<int>(depth_msg->is_bigendian);
        depth_encoding = depth_msg->encoding;
        depth_was_new = (depth_seq != last_seen_depth_seq_);
        last_seen_depth_seq_ = depth_seq;

        if (preprocess_depth_in_cpp && depth_seq != last_processed_depth_seq_) {
          const auto td0 = SteadyClock::now();
          try {
            DepthPreprocessResult res = preprocess_depth_core(
                depth_msg->data.data(),
                depth_msg->data.size(),
                depth_h,
                depth_w,
                depth_step,
                depth_encoding,
                depth_bigendian != 0,
                cfg_.target_size,
                cfg_.near_clip,
                cfg_.far_clip,
                cfg_.rotate_depth_180);
            cached_depth_norm_ = std::move(res.norm);
            cached_zero_invalid_ratio_ = res.zero_invalid_ratio;
            cached_valid_min_m_ = res.valid_min_m;
            cached_top_mean_m_ = res.top_mean_m;
            cached_bottom_mean_m_ = res.bottom_mean_m;
            last_processed_depth_seq_ = depth_seq;
          } catch (const std::exception& exc) {
            depth_error_msg = exc.what();
            std::lock_guard<std::mutex> lock(depth_mutex_);
            depth_decode_errors_ += 1;
            depth_errs = depth_decode_errors_;
          }
          cpp_depth_ms =
              std::chrono::duration<double, std::milli>(SteadyClock::now() - td0).count();
        }
      }
    }

    const double cpp_snapshot_ms =
        std::chrono::duration<double, std::milli>(SteadyClock::now() - t_start).count();

    py::dict out;
    out["ready_proprio"] = (has_imu && has_leg && has_waist && has_arm);
    out["has_imu"] = has_imu;
    out["has_leg"] = has_leg;
    out["has_waist"] = has_waist;
    out["has_arm"] = has_arm;
    out["has_head"] = has_head;
    out["has_depth"] = static_cast<bool>(depth_msg);

    out["quat_bytes"] = py::bytes(
        reinterpret_cast<const char*>(quat_wxyz.data()), sizeof(float) * quat_wxyz.size());
    out["ang_vel_bytes"] =
        py::bytes(reinterpret_cast<const char*>(ang_vel.data()), sizeof(float) * ang_vel.size());
    out["q_bytes"] = py::bytes(reinterpret_cast<const char*>(q.data()), sizeof(float) * q.size());
    out["dq_bytes"] =
        py::bytes(reinterpret_cast<const char*>(dq.data()), sizeof(float) * dq.size());

    out["depth_seq"] = depth_seq;
    out["depth_was_new"] = depth_was_new;
    out["depth_width"] = depth_w;
    out["depth_height"] = depth_h;
    out["depth_step"] = depth_step;
    out["depth_is_bigendian"] = depth_bigendian;
    out["depth_encoding"] = depth_encoding;
    out["depth_error"] = depth_error_msg;

    if (preprocess_depth_in_cpp) {
      out["depth_norm_bytes"] = py::bytes(
          reinterpret_cast<const char*>(cached_depth_norm_.data()),
          sizeof(float) * cached_depth_norm_.size());
      out["depth_zero_invalid_ratio"] = cached_zero_invalid_ratio_;
      out["depth_valid_min_m"] = cached_valid_min_m_;
      out["depth_top_mean_m"] = cached_top_mean_m_;
      out["depth_bottom_mean_m"] = cached_bottom_mean_m_;
    } else if (depth_msg) {
      out["depth_raw_bytes"] = py::bytes(
          reinterpret_cast<const char*>(depth_msg->data.data()), depth_msg->data.size());
    } else {
      out["depth_raw_bytes"] = py::bytes();
    }

    out["cpp_snapshot_ms"] = cpp_snapshot_ms;
    out["cpp_depth_ms"] = cpp_depth_ms;
    out["depth_transport_ms"] = depth_transport_ms;
    out["depth_age_ms"] = depth_age_ms;
    out["imu_age_ms"] = imu_age_ms;
    out["joint_age_ms"] = joint_age_ms;

    out["depth_rx_count"] = depth_rx;
    out["depth_decode_errors"] = depth_errs;
    out["imu_rx_count"] = imu_rx;
    out["leg_rx_count"] = leg_rx;
    out["waist_rx_count"] = waist_rx;
    out["arm_rx_count"] = arm_rx;
    out["head_rx_count"] = head_rx;

    out["head_yaw_rad"] = head_yaw;
    out["head_pitch_rad"] = head_pitch;
    out["head_yaw_max_abs_rad"] = head_yaw_max;
    out["head_pitch_max_abs_rad"] = head_pitch_max;
    return out;
  }

 private:
  void on_depth(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }
    const auto now_steady = std::chrono::steady_clock::now();
    double transport_ms = std::numeric_limits<double>::quiet_NaN();
    if (msg->header.stamp.sec > 1000000000) {
      const double now_wall_s =
          std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
              .count();
      const double stamp_s = static_cast<double>(msg->header.stamp.sec) +
                             static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
      transport_ms = (now_wall_s - stamp_s) * 1000.0;
    }
    std::lock_guard<std::mutex> lock(depth_mutex_);
    latest_depth_msg_ = msg;
    depth_recv_steady_ = now_steady;
    latest_depth_transport_ms_ = transport_ms;
    depth_seq_ += 1;
    depth_rx_count_ += 1;
  }

  void on_imu(const sensor_msgs::msg::Imu::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }
    const auto now_steady = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(proprio_mutex_);
    // Convert ROS (x, y, z, w) -> MuJoCo [w, x, y, z]
    base_quat_wxyz_[0] = static_cast<float>(msg->orientation.w);
    base_quat_wxyz_[1] = static_cast<float>(msg->orientation.x);
    base_quat_wxyz_[2] = static_cast<float>(msg->orientation.y);
    base_quat_wxyz_[3] = static_cast<float>(msg->orientation.z);
    base_ang_vel_[0] = static_cast<float>(msg->angular_velocity.x);
    base_ang_vel_[1] = static_cast<float>(msg->angular_velocity.y);
    base_ang_vel_[2] = static_cast<float>(msg->angular_velocity.z);
    imu_recv_steady_ = now_steady;
    has_imu_ = true;
    imu_rx_count_ += 1;
  }

  void on_joint_state(int area_idx, const aimdk_msgs::msg::JointStateArray::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }
    const auto now_steady = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(proprio_mutex_);
    for (const auto& js : msg->joints) {
      const auto it = joint_name_to_idx_.find(js.name);
      if (it != joint_name_to_idx_.end()) {
        const int idx = it->second;
        q_measured_[static_cast<size_t>(idx)] = static_cast<float>(js.position);
        dq_measured_[static_cast<size_t>(idx)] = static_cast<float>(js.velocity);
        seen_canonical_mask_ |= (1U << static_cast<uint32_t>(idx));
      } else if (!js.name.empty()) {
        unknown_joint_names_.insert(js.name);
      }
    }
    area_recv_steady_[static_cast<size_t>(area_idx)] = now_steady;
    if (area_idx == 0) {
      has_leg_ = true;
      leg_rx_count_ += 1;
    } else if (area_idx == 1) {
      has_waist_ = true;
      waist_rx_count_ += 1;
    } else if (area_idx == 2) {
      has_arm_ = true;
      arm_rx_count_ += 1;
    }
  }

  void on_head_state(const aimdk_msgs::msg::JointStateArray::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }
    std::lock_guard<std::mutex> lock(proprio_mutex_);
    for (const auto& js : msg->joints) {
      if (js.name == "head_yaw_joint") {
        head_yaw_rad_ = static_cast<float>(js.position);
        head_yaw_max_abs_rad_ = std::max(head_yaw_max_abs_rad_, std::fabs(head_yaw_rad_));
      } else if (js.name == "head_pitch_joint") {
        head_pitch_rad_ = static_cast<float>(js.position);
        head_pitch_max_abs_rad_ = std::max(head_pitch_max_abs_rad_, std::fabs(head_pitch_rad_));
      }
    }
    has_head_ = true;
    head_rx_count_ += 1;
  }

  BridgeConfig cfg_;
  std::unordered_map<std::string, int> joint_name_to_idx_;

  std::shared_ptr<rclcpp::Context> context_;
  std::shared_ptr<rclcpp::Node> node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
  std::thread spin_thread_;
  std::atomic<bool> running_{false};

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr leg_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr waist_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr arm_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr head_sub_;

  // Proprioception state protected by proprio_mutex_
  std::mutex proprio_mutex_;
  bool has_imu_ = false;
  bool has_leg_ = false;
  bool has_waist_ = false;
  bool has_arm_ = false;
  bool has_head_ = false;
  std::array<float, 4> base_quat_wxyz_;
  std::array<float, 3> base_ang_vel_;
  std::array<float, kNumActions> q_measured_;
  std::array<float, kNumActions> dq_measured_;
  std::chrono::steady_clock::time_point imu_recv_steady_{};
  std::array<std::chrono::steady_clock::time_point, 3> area_recv_steady_{};
  uint64_t imu_rx_count_ = 0;
  uint64_t leg_rx_count_ = 0;
  uint64_t waist_rx_count_ = 0;
  uint64_t arm_rx_count_ = 0;
  uint64_t head_rx_count_ = 0;
  uint32_t seen_canonical_mask_ = 0;
  std::unordered_set<std::string> unknown_joint_names_;
  float head_yaw_rad_ = 0.0f;
  float head_pitch_rad_ = 0.0f;
  float head_yaw_max_abs_rad_ = 0.0f;
  float head_pitch_max_abs_rad_ = 0.0f;

  // Depth message pointer protected by depth_mutex_
  std::mutex depth_mutex_;
  sensor_msgs::msg::Image::ConstSharedPtr latest_depth_msg_;
  std::chrono::steady_clock::time_point depth_recv_steady_{};
  double latest_depth_transport_ms_ = std::numeric_limits<double>::quiet_NaN();
  uint64_t depth_seq_ = 0;
  uint64_t depth_rx_count_ = 0;
  uint64_t depth_decode_errors_ = 0;

  // Snapshot-thread-only cached depth result
  uint64_t last_seen_depth_seq_ = 0;
  uint64_t last_processed_depth_seq_ = 0;
  std::vector<float> cached_depth_norm_;
  float cached_zero_invalid_ratio_ = 1.0f;
  float cached_valid_min_m_ = 3.0f;
  float cached_top_mean_m_ = 3.0f;
  float cached_bottom_mean_m_ = 3.0f;
};

// Standalone Python-callable wrapper using standard Python buffer protocol (NumPy 1.x / 2.x safe).
static py::dict preprocess_depth_cpp_py(
    py::buffer buf,
    int height,
    int width,
    int step,
    const std::string& encoding,
    bool is_bigendian,
    int target_size,
    float near_clip,
    float far_clip,
    bool rotate_180) {
  py::buffer_info info = buf.request(false);
  if (info.ptr == nullptr) {
    throw std::invalid_argument("Null buffer passed to preprocess_depth_cpp");
  }
  const size_t total_bytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
  DepthPreprocessResult res;
  {
    py::gil_scoped_release release;
    res = preprocess_depth_core(
        static_cast<const uint8_t*>(info.ptr),
        total_bytes,
        height,
        width,
        step,
        encoding,
        is_bigendian,
        target_size,
        near_clip,
        far_clip,
        rotate_180);
  }
  py::dict out;
  out["depth_norm_bytes"] =
      py::bytes(reinterpret_cast<const char*>(res.norm.data()), sizeof(float) * res.norm.size());
  out["zero_invalid_ratio"] = res.zero_invalid_ratio;
  out["valid_min_m"] = res.valid_min_m;
  out["top_mean_m"] = res.top_mean_m;
  out["bottom_mean_m"] = res.bottom_mean_m;
  return out;
}

}  // namespace ssr_bridge

PYBIND11_MODULE(_ssr_ros2_bridge, m) {
  m.doc() = "Read-only C++ rclcpp + pybind11 bridge for SSR head-camera 50 Hz stress testing";

  py::class_<ssr_bridge::BridgeConfig>(m, "BridgeConfig")
      .def(py::init<>())
      .def_readwrite("node_name", &ssr_bridge::BridgeConfig::node_name)
      .def_readwrite("depth_topic", &ssr_bridge::BridgeConfig::depth_topic)
      .def_readwrite("imu_topic", &ssr_bridge::BridgeConfig::imu_topic)
      .def_readwrite("leg_topic", &ssr_bridge::BridgeConfig::leg_topic)
      .def_readwrite("waist_topic", &ssr_bridge::BridgeConfig::waist_topic)
      .def_readwrite("arm_topic", &ssr_bridge::BridgeConfig::arm_topic)
      .def_readwrite("head_topic", &ssr_bridge::BridgeConfig::head_topic)
      .def_readwrite("target_size", &ssr_bridge::BridgeConfig::target_size)
      .def_readwrite("near_clip", &ssr_bridge::BridgeConfig::near_clip)
      .def_readwrite("far_clip", &ssr_bridge::BridgeConfig::far_clip)
      .def_readwrite("rotate_depth_180", &ssr_bridge::BridgeConfig::rotate_depth_180)
      .def_readwrite("domain_id", &ssr_bridge::BridgeConfig::domain_id);

  py::class_<ssr_bridge::SsrRos2ShadowBridge>(m, "SsrRos2ShadowBridge")
      .def(py::init<const ssr_bridge::BridgeConfig&>(), py::arg("config") = ssr_bridge::BridgeConfig())
      .def("start", &ssr_bridge::SsrRos2ShadowBridge::start)
      .def("stop", &ssr_bridge::SsrRos2ShadowBridge::stop)
      .def("is_running", &ssr_bridge::SsrRos2ShadowBridge::is_running)
      .def("reset_stats", &ssr_bridge::SsrRos2ShadowBridge::reset_stats)
      .def("audit_topics", &ssr_bridge::SsrRos2ShadowBridge::audit_topics)
      .def("snapshot",
           &ssr_bridge::SsrRos2ShadowBridge::snapshot,
           py::arg("preprocess_depth_in_cpp") = true)
      .def("__enter__",
           [](ssr_bridge::SsrRos2ShadowBridge& self) -> ssr_bridge::SsrRos2ShadowBridge& {
             self.start();
             return self;
           },
           py::return_value_policy::reference_internal)
      .def("__exit__",
           [](ssr_bridge::SsrRos2ShadowBridge& self, py::object, py::object, py::object) {
             self.stop();
           });

  m.def("preprocess_depth_cpp",
        &ssr_bridge::preprocess_depth_cpp_py,
        py::arg("buffer"),
        py::arg("height"),
        py::arg("width"),
        py::arg("step") = 0,
        py::arg("encoding") = "16UC1",
        py::arg("is_bigendian") = false,
        py::arg("target_size") = ssr_bridge::kDefaultTargetSize,
        py::arg("near_clip") = 0.1f,
        py::arg("far_clip") = 3.0f,
        py::arg("rotate_180") = true);

  m.attr("CANONICAL_JOINT_NAMES") = std::vector<std::string>(
      ssr_bridge::kCanonicalJointNames.begin(), ssr_bridge::kCanonicalJointNames.end());
  m.attr("READ_ONLY") = true;
}
