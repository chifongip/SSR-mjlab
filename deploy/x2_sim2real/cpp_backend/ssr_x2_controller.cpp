#include "ssr_x2_controller.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

namespace ssr_x2 {

namespace {

void ensure_ros_log_dir() {
  if (std::getenv("ROS_LOG_DIR") == nullptr) {
    try {
      std::filesystem::create_directories("/tmp/ssr_x2_ros_logs");
      setenv("ROS_LOG_DIR", "/tmp/ssr_x2_ros_logs", 0);
    } catch (...) {
    }
  }
}

bool fits_float(double value) {
  return std::isfinite(value) && std::abs(value) <= static_cast<double>(std::numeric_limits<float>::max());
}

void validate_gains(
    const std::vector<double>& stiffness,
    const std::vector<double>& damping,
    size_t expected_size) {
  if (stiffness.size() != expected_size || damping.size() != expected_size) {
    throw std::invalid_argument("stiffness and damping must match joint_names length");
  }
  for (double value : stiffness) {
    if (!std::isfinite(value) || value < 0.0) {
      throw std::invalid_argument("stiffness must contain only finite, non-negative values");
    }
  }
  for (double value : damping) {
    if (!std::isfinite(value) || value < 0.0) {
      throw std::invalid_argument("damping must contain only finite, non-negative values");
    }
  }
}

const char* safety_state_name(SafetyState s) {
  switch (s) {
    case SafetyState::ACTIVE:
      return "ACTIVE";
    case SafetyState::HOLD:
      return "HOLD";
    case SafetyState::DAMPING:
      return "DAMPING";
  }
  return "UNKNOWN";
}

const char* safety_fault_name(SafetyFault f) {
  switch (f) {
    case SafetyFault::NONE:
      return "NONE";
    case SafetyFault::COMMAND_TIMEOUT:
      return "COMMAND_TIMEOUT";
    case SafetyFault::STATE_TIMEOUT:
      return "STATE_TIMEOUT";
    case SafetyFault::INVALID_STATE:
      return "INVALID_STATE";
  }
  return "UNKNOWN";
}

const char* command_mode_name(CommandMode m) {
  switch (m) {
    case CommandMode::IDLE:
      return "IDLE";
    case CommandMode::POSITION:
      return "POSITION";
    case CommandMode::PASSIVE:
      return "PASSIVE";
    case CommandMode::DAMPING:
      return "DAMPING";
  }
  return "UNKNOWN";
}

std::string reliability_to_string(rclcpp::ReliabilityPolicy p) {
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

std::string durability_to_string(rclcpp::DurabilityPolicy p) {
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

std::string to_upper_ascii(const std::string& s) {
  std::string out = s;
  for (char& ch : out) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return out;
}

inline uint16_t read_u16(const uint8_t* ptr, bool big_endian) {
  uint16_t v = 0;
  if (!big_endian) {
    std::memcpy(&v, ptr, sizeof(uint16_t));
  } else {
    v = static_cast<uint16_t>((static_cast<uint16_t>(ptr[0]) << 8) |
                              static_cast<uint16_t>(ptr[1]));
  }
  return v;
}

inline float read_f32(const uint8_t* ptr, bool big_endian) {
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

void resample_1d_rows(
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
      const double center = (static_cast<double>(x) + 0.5) * scale;
      const double support = 0.5 * scale;
      const int k_min = std::max(0, static_cast<int>(std::floor(center - support)) - 1);
      const int k_max = std::min(src_w - 1, static_cast<int>(std::ceil(center + support)) + 1);
      int first_k = -1;
      int last_k = -1;
      for (int k = k_min; k <= k_max; ++k) {
        const double d = (static_cast<double>(k) + 0.5 - center) / scale;
        if (d > -0.5 && d <= 0.5) {
          if (first_k < 0) first_k = k;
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

void resample_1d_cols(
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
          if (first_k < 0) first_k = k;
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

void finalize_depth_metrics(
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
      if (d < min_valid) min_valid = d;
    } else {
      invalid_cnt += 1;
    }
  }

  res.zero_invalid_ratio = n > 0 ? static_cast<float>(invalid_cnt) / static_cast<float>(n) : 1.0f;
  res.valid_min_m = any_valid ? min_valid : far_clip;

  const int band_rows = std::min(6, target_size);
  double top_sum = 0.0;
  double bot_sum = 0.0;
  const int band_n = band_rows * target_size;
  for (int r = 0; r < band_rows; ++r) {
    for (int c = 0; c < target_size; ++c) {
      top_sum += static_cast<double>(
          depth_m[static_cast<size_t>(r) * static_cast<size_t>(target_size) + static_cast<size_t>(c)]);
      const int br = target_size - 1 - r;
      bot_sum += static_cast<double>(
          depth_m[static_cast<size_t>(br) * static_cast<size_t>(target_size) + static_cast<size_t>(c)]);
    }
  }
  res.top_mean_m = band_n > 0 ? static_cast<float>(top_sum / static_cast<double>(band_n)) : far_clip;
  res.bottom_mean_m = band_n > 0 ? static_cast<float>(bot_sum / static_cast<double>(band_n)) : far_clip;
}

}  // namespace

DepthPreprocessResult preprocess_depth_core(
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

  const int cw = (width > height) ? height : width;
  const int ch = height;
  const int x0 = (width > height) ? ((width - height) / 2) : 0;
  const int src_x0 = rotate_180 ? (width - x0 - cw) : x0;

  DepthPreprocessResult res;
  const size_t out_n = static_cast<size_t>(target_size) * static_cast<size_t>(target_size);
  std::vector<float> depth_out(out_n, far_clip);
  std::vector<uint8_t> has_valid(out_n, 0);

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
                const uint16_t clamped = v < near_mm ? near_mm : (v > far_mm ? far_mm : v);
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

  // General fallback for non-divisible resolutions.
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

SsrX2Controller::SsrX2Controller(const ControllerConfig& cfg)
    : cfg_(cfg),
      q_(cfg.joint_names.size(), 0.0f),
      dq_(cfg.joint_names.size(), 0.0f),
      tau_est_(cfg.joint_names.size(), 0.0f),
      joint_received_(cfg.joint_names.size(), false),
      joint_update_times_(cfg.joint_names.size()),
      cached_depth_norm_(
          static_cast<size_t>(std::max(1, cfg.depth_target_size)) *
              static_cast<size_t>(std::max(1, cfg.depth_target_size)),
          1.0f),
      stiffness_(cfg.stiffness),
      damping_(cfg.damping),
      latest_positions_(cfg.joint_names.size(), 0.0),
      hold_positions_(cfg.joint_names.size(), 0.0),
      zero_commands_(cfg.joint_names.size(), 0.0),
      damping_commands_(cfg.joint_names.size(), 0.0),
      mode_damping_(cfg.shutdown_damping),
      safety_state_since_(std::chrono::steady_clock::now()) {
  if (cfg_.joint_names.empty()) {
    throw std::invalid_argument("joint_names must not be empty");
  }
  if (!std::isfinite(cfg_.control_dt) || !std::isfinite(cfg_.publish_dt) ||
      !std::isfinite(cfg_.state_timeout) || !std::isfinite(cfg_.state_damping_timeout) ||
      !std::isfinite(cfg_.command_timeout) || !std::isfinite(cfg_.command_damping_timeout) ||
      !std::isfinite(cfg_.shutdown_damping) || !std::isfinite(cfg_.shutdown_publish_duration) ||
      cfg_.control_dt <= 0.0 || cfg_.publish_dt <= 0.0 ||
      cfg_.state_timeout <= 0.0 || cfg_.state_damping_timeout <= 0.0 ||
      cfg_.command_timeout <= 0.0 || cfg_.command_damping_timeout <= 0.0 ||
      cfg_.shutdown_damping < 0.0 || cfg_.shutdown_publish_duration < 0.0) {
    throw std::invalid_argument("Timing values must be finite positive and damping non-negative");
  }
  if (cfg_.state_damping_timeout < cfg_.state_timeout ||
      cfg_.command_damping_timeout < cfg_.command_timeout) {
    throw std::invalid_argument("Damping timeouts must not be shorter than hold timeouts");
  }
  if (cfg_.depth_target_size <= 0 || !std::isfinite(cfg_.depth_near_clip) ||
      !std::isfinite(cfg_.depth_far_clip) || cfg_.depth_far_clip <= cfg_.depth_near_clip ||
      cfg_.depth_near_clip <= 0.0f) {
    throw std::invalid_argument("Invalid depth preprocessing config");
  }
  if (cfg_.enable_joy && (cfg_.joy_topic.empty() || cfg_.joy_queue_capacity == 0)) {
    throw std::invalid_argument("joy_topic must be non-empty and joy_queue_capacity > 0");
  }

  validate_gains(cfg_.stiffness, cfg_.damping, cfg_.joint_names.size());

  std::set<std::string> unique_joints(cfg_.joint_names.begin(), cfg_.joint_names.end());
  if (unique_joints.size() != cfg_.joint_names.size()) {
    throw std::invalid_argument("joint_names must not contain duplicates");
  }
  for (size_t i = 0; i < cfg_.joint_names.size(); ++i) {
    joint_index_[cfg_.joint_names[i]] = i;
  }

  std::set<std::string> grouped_joints;
  const std::vector<const std::vector<std::string>*> groups = {
      &cfg_.leg_joint_names, &cfg_.waist_joint_names, &cfg_.arm_joint_names, &cfg_.head_joint_names};
  for (const auto* grp : groups) {
    for (const auto& name : *grp) {
      if (joint_index_.find(name) == joint_index_.end()) {
        throw std::invalid_argument("Joint group contains unknown joint name: " + name);
      }
      if (!grouped_joints.insert(name).second) {
        throw std::invalid_argument("Joint appears in multiple command groups: " + name);
      }
    }
  }
  if (grouped_joints != unique_joints) {
    throw std::invalid_argument("Command joint groups must cover every configured joint exactly once");
  }

  initialize_command_buffer(leg_cmd_, cfg_.leg_joint_names);
  initialize_command_buffer(waist_cmd_, cfg_.waist_joint_names);
  initialize_command_buffer(arm_cmd_, cfg_.arm_joint_names);
  initialize_command_buffer(head_cmd_, cfg_.head_joint_names);

  ensure_ros_log_dir();

  try {
    context_ = std::make_shared<rclcpp::Context>();
    rclcpp::InitOptions init_opts;
    if (cfg_.domain_id >= 0) {
      init_opts.set_domain_id(static_cast<size_t>(cfg_.domain_id));
    }
    context_->init(0, nullptr, init_opts);

    rclcpp::NodeOptions node_opts;
    node_opts.context(context_);
    node_ = std::make_shared<rclcpp::Node>(cfg_.node_name, node_opts);

    rclcpp::ExecutorOptions exec_opts;
    exec_opts.context = context_;
    executor_ = std::make_shared<rclcpp::executors::MultiThreadedExecutor>(exec_opts, 4);

    joint_callback_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    imu_callback_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    depth_callback_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    joy_callback_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    auto sensor_qos = rclcpp::SensorDataQoS().keep_last(1);
    auto joy_qos = rclcpp::SensorDataQoS().keep_last(10);
    auto cmd_qos = rclcpp::SensorDataQoS().keep_last(1);

    rclcpp::SubscriptionOptions joint_opts;
    joint_opts.callback_group = joint_callback_group_;
    rclcpp::SubscriptionOptions imu_opts;
    imu_opts.callback_group = imu_callback_group_;
    rclcpp::SubscriptionOptions depth_opts;
    depth_opts.callback_group = depth_callback_group_;
    rclcpp::SubscriptionOptions joy_opts;
    joy_opts.callback_group = joy_callback_group_;

    leg_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.leg_state_topic, sensor_qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) { on_joint_state(0, msg); },
        joint_opts);
    waist_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.waist_state_topic, sensor_qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) { on_joint_state(1, msg); },
        joint_opts);
    arm_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.arm_state_topic, sensor_qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) { on_joint_state(2, msg); },
        joint_opts);
    head_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
        cfg_.head_state_topic, sensor_qos,
        [this](const aimdk_msgs::msg::JointStateArray::ConstSharedPtr msg) { on_joint_state(3, msg); },
        joint_opts);
    imu_sub_ = node_->create_subscription<sensor_msgs::msg::Imu>(
        cfg_.imu_topic, sensor_qos,
        [this](const sensor_msgs::msg::Imu::ConstSharedPtr msg) { on_imu(msg); },
        imu_opts);
    if (!cfg_.depth_topic.empty()) {
      depth_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(
          cfg_.depth_topic, sensor_qos,
          [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) { on_depth(msg); },
          depth_opts);
    }
    if (cfg_.enable_joy) {
      joy_sub_ = node_->create_subscription<sensor_msgs::msg::Joy>(
          cfg_.joy_topic, joy_qos,
          [this](const sensor_msgs::msg::Joy::ConstSharedPtr msg) { on_joy(msg); },
          joy_opts);
    }

    // Strict --dry-run (act=false) invariant: zero publishers and zero publish thread.
    if (cfg_.act) {
      leg_pub_ = node_->create_publisher<aimdk_msgs::msg::JointCommandArray>(
          cfg_.leg_command_topic, cmd_qos);
      waist_pub_ = node_->create_publisher<aimdk_msgs::msg::JointCommandArray>(
          cfg_.waist_command_topic, cmd_qos);
      arm_pub_ = node_->create_publisher<aimdk_msgs::msg::JointCommandArray>(
          cfg_.arm_command_topic, cmd_qos);
      head_pub_ = node_->create_publisher<aimdk_msgs::msg::JointCommandArray>(
          cfg_.head_command_topic, cmd_qos);
    }

    executor_->add_node(node_);
    spin_thread_ = std::thread([this]() {
      try {
        executor_->spin();
      } catch (...) {
      }
      spin_finished_.store(true);
    });

    if (cfg_.act) {
      publish_running_.store(true);
      publish_thread_ = std::thread(&SsrX2Controller::publish_loop, this);
    }
  } catch (...) {
    shutdown();
    throw;
  }
}

SsrX2Controller::~SsrX2Controller() {
  shutdown();
}

void SsrX2Controller::initialize_command_buffer(
    CommandBuffer& buf, const std::vector<std::string>& names) {
  buf.indices.clear();
  buf.message.joints.clear();
  buf.indices.reserve(names.size());
  buf.message.joints.reserve(names.size());
  for (const auto& name : names) {
    buf.indices.push_back(joint_index_.at(name));
    aimdk_msgs::msg::JointCommand cmd;
    cmd.name = name;
    cmd.position = 0.0;
    cmd.velocity = 0.0;
    cmd.effort = 0.0;
    cmd.stiffness = 0.0;
    cmd.damping = 0.0;
    buf.message.joints.push_back(std::move(cmd));
  }
}

void SsrX2Controller::update_command_buffer(
    CommandBuffer& buf,
    const std::vector<double>& positions,
    const std::vector<double>& stiffness,
    const std::vector<double>& damping) {
  for (size_t i = 0; i < buf.indices.size(); ++i) {
    const size_t idx = buf.indices[i];
    auto& cmd = buf.message.joints[i];
    cmd.position = positions[idx];
    cmd.velocity = 0.0;
    cmd.effort = 0.0;
    cmd.stiffness = stiffness[idx];
    cmd.damping = damping[idx];
  }
}

void SsrX2Controller::publish_buffer(
    CommandBuffer& buf,
    const std::vector<double>& positions,
    const std::vector<double>& stiffness,
    const std::vector<double>& damping,
    const rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr& pub) {
  if (!pub || buf.indices.empty()) return;
  update_command_buffer(buf, positions, stiffness, damping);
  pub->publish(buf.message);
}

bool SsrX2Controller::self_check(double timeout_sec) {
  if (!std::isfinite(timeout_sec) || timeout_sec < 0.0) {
    throw std::invalid_argument("timeout_sec must be finite and non-negative");
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_sec);
  while (std::chrono::steady_clock::now() < deadline) {
    if (state_is_fresh(cfg_.state_timeout)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return state_is_fresh(cfg_.state_timeout);
}

bool SsrX2Controller::state_is_fresh(double timeout_sec) {
  return get_state_freshness_report(timeout_sec).required_streams_fresh;
}

FreshnessReport SsrX2Controller::get_state_freshness_report(double timeout_sec) {
  if (!std::isfinite(timeout_sec) || timeout_sec <= 0.0) {
    throw std::invalid_argument("state freshness timeout must be finite and positive");
  }
  FreshnessReport report;
  const auto now = std::chrono::steady_clock::now();

  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    report.imu_received = imu_received_;
    if (imu_received_) {
      report.imu_age_sec = std::chrono::duration<double>(now - imu_update_time_).count();
      if (*report.imu_age_sec > timeout_sec) {
        report.reasons.push_back("imu_stale");
      }
    } else {
      report.reasons.push_back("imu_missing");
    }
  }

  {
    std::lock_guard<std::mutex> lock(joint_mutex_);
    for (size_t i = 0; i < cfg_.joint_names.size(); ++i) {
      const auto& name = cfg_.joint_names[i];
      if (!joint_received_[i]) {
        report.missing_joint_names.push_back(name);
        continue;
      }
      const double age = std::chrono::duration<double>(now - joint_update_times_[i]).count();
      report.joint_age_sec[name] = age;
      if (age > timeout_sec) {
        report.stale_joint_names.push_back(name);
      }
    }
    if (!report.missing_joint_names.empty()) report.reasons.push_back("joints_missing");
    if (!report.stale_joint_names.empty()) report.reasons.push_back("joints_stale");
  }

  report.required_streams_fresh = report.reasons.empty();
  return report;
}

SafetyStatus SsrX2Controller::build_safety_status_locked(
    std::chrono::steady_clock::time_point now) const {
  SafetyStatus st;
  st.state = safety_state_name(safety_state_);
  st.fault = safety_fault_name(safety_fault_);
  st.latched = watchdog_tripped_;
  st.command_mode = command_mode_name(command_mode_);
  if (command_received_) {
    st.command_age_sec = std::chrono::duration<double>(now - last_command_time_).count();
  }
  st.state_age_sec = std::chrono::duration<double>(now - safety_state_since_).count();
  return st;
}

SafetyStatus SsrX2Controller::get_safety_status() {
  std::lock_guard<std::mutex> lock(command_mutex_);
  return build_safety_status_locked(std::chrono::steady_clock::now());
}

RobotSnapshot SsrX2Controller::snapshot() {
  using SteadyClock = std::chrono::steady_clock;
  const auto t_start = SteadyClock::now();

  RobotSnapshot snap;
  snap.q.resize(cfg_.joint_names.size(), 0.0f);
  snap.dq.resize(cfg_.joint_names.size(), 0.0f);
  snap.tau_est.resize(cfg_.joint_names.size(), 0.0f);
  snap.joint_age_sec.assign(cfg_.joint_names.size(), std::numeric_limits<double>::infinity());

  {
    std::lock_guard<std::mutex> lock(joint_mutex_);
    snap.tick = joint_tick_;
    snap.q = q_;
    snap.dq = dq_;
    snap.tau_est = tau_est_;
    snap.leg_rx_count = leg_rx_count_;
    snap.waist_rx_count = waist_rx_count_;
    snap.arm_rx_count = arm_rx_count_;
    snap.head_rx_count = head_rx_count_;
    bool all_rx = true;
    double max_age = 0.0;
    for (size_t i = 0; i < joint_received_.size(); ++i) {
      if (joint_received_[i]) {
        const double age = std::chrono::duration<double>(t_start - joint_update_times_[i]).count();
        snap.joint_age_sec[i] = age;
        if (age > max_age) max_age = age;
      } else {
        all_rx = false;
      }
    }
    snap.all_joints_received = all_rx;
    snap.max_joint_age_sec = all_rx ? max_age : std::numeric_limits<double>::infinity();
  }

  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    snap.has_imu = imu_received_;
    snap.quat_wxyz = quat_wxyz_;
    snap.ang_vel = ang_vel_;
    snap.lin_acc = lin_acc_;
    snap.imu_rx_count = imu_rx_count_;
    if (imu_received_) {
      snap.imu_age_sec = std::chrono::duration<double>(t_start - imu_update_time_).count();
    }
  }

  {
    std::lock_guard<std::mutex> lock(joy_mutex_);
    snap.joy_rx_count = joy_rx_count_;
  }

  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    snap.safety = build_safety_status_locked(t_start);
  }

  sensor_msgs::msg::Image::ConstSharedPtr depth_msg;
  std::chrono::steady_clock::time_point depth_recv_time{};
  uint64_t depth_seq = 0;
  uint64_t depth_rx = 0;
  uint64_t depth_errs = 0;
  double depth_transport_ms = std::numeric_limits<double>::quiet_NaN();
  {
    std::lock_guard<std::mutex> lock(depth_mutex_);
    depth_msg = latest_depth_msg_;
    depth_recv_time = latest_depth_recv_time_;
    depth_seq = depth_seq_;
    depth_rx = depth_rx_count_;
    depth_errs = depth_decode_errors_;
    depth_transport_ms = latest_depth_transport_ms_;
  }

  {
    std::lock_guard<std::mutex> cache_lock(depth_cache_mutex_);
    snap.has_depth = static_cast<bool>(depth_msg);
    snap.depth_seq = depth_seq;
    snap.depth_rx_count = depth_rx;
    snap.depth_decode_errors = depth_errs;
    snap.depth_transport_ms = depth_transport_ms;

    if (depth_msg) {
      snap.depth_width = static_cast<int>(depth_msg->width);
      snap.depth_height = static_cast<int>(depth_msg->height);
      snap.depth_encoding = depth_msg->encoding;
      snap.depth_was_new = (depth_seq != last_seen_depth_seq_);
      last_seen_depth_seq_ = depth_seq;

      if (depth_seq != last_processed_depth_seq_) {
        const auto td0 = SteadyClock::now();
        try {
          DepthPreprocessResult res = preprocess_depth_core(
              depth_msg->data.data(),
              depth_msg->data.size(),
              static_cast<int>(depth_msg->height),
              static_cast<int>(depth_msg->width),
              static_cast<int>(depth_msg->step),
              depth_msg->encoding,
              depth_msg->is_bigendian != 0,
              cfg_.depth_target_size,
              cfg_.depth_near_clip,
              cfg_.depth_far_clip,
              cfg_.rotate_depth_180);
          cached_depth_norm_ = std::move(res.norm);
          cached_zero_invalid_ratio_ = res.zero_invalid_ratio;
          cached_valid_min_m_ = res.valid_min_m;
          cached_top_mean_m_ = res.top_mean_m;
          cached_bottom_mean_m_ = res.bottom_mean_m;
          cached_depth_valid_ = true;
          last_valid_depth_recv_time_ = depth_recv_time;
          last_processed_depth_seq_ = depth_seq;
        } catch (const std::exception& exc) {
          snap.depth_error = exc.what();
          last_processed_depth_seq_ = depth_seq;
          std::lock_guard<std::mutex> lock(depth_mutex_);
          ++depth_decode_errors_;
          snap.depth_decode_errors = depth_decode_errors_;
        }
        snap.cpp_depth_ms =
            std::chrono::duration<double, std::milli>(SteadyClock::now() - td0).count();
      }
    }

    snap.depth_valid = cached_depth_valid_;
    snap.depth_norm = cached_depth_norm_;
    snap.depth_zero_invalid_ratio = cached_zero_invalid_ratio_;
    snap.depth_valid_min_m = cached_valid_min_m_;
    snap.depth_top_mean_m = cached_top_mean_m_;
    snap.depth_bottom_mean_m = cached_bottom_mean_m_;
    if (cached_depth_valid_) {
      snap.depth_age_sec =
          std::chrono::duration<double>(SteadyClock::now() - last_valid_depth_recv_time_).count();
    }
  }

  snap.cpp_snapshot_ms =
      std::chrono::duration<double, std::milli>(SteadyClock::now() - t_start).count();
  return snap;
}

JoyPollResult SsrX2Controller::poll_joy() {
  JoyPollResult result;
  std::lock_guard<std::mutex> lock(joy_mutex_);
  result.samples.assign(
      std::make_move_iterator(joy_samples_.begin()),
      std::make_move_iterator(joy_samples_.end()));
  joy_samples_.clear();
  result.has_received = joy_received_;
  result.dropped_samples = joy_dropped_samples_;
  if (joy_received_) {
    result.age_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - joy_last_recv_time_)
            .count();
  }
  return result;
}

TopicAuditResult SsrX2Controller::audit_topics() {
  if (!node_) {
    throw std::runtime_error("Controller is shut down");
  }

  TopicAuditResult out;
  uint64_t c_leg = 0, c_waist = 0, c_arm = 0, c_head = 0, c_imu = 0, c_depth = 0, c_joy = 0;

  {
    std::lock_guard<std::mutex> lock(joint_mutex_);
    c_leg = leg_rx_count_;
    c_waist = waist_rx_count_;
    c_arm = arm_rx_count_;
    c_head = head_rx_count_;
    for (size_t i = 0; i < cfg_.joint_names.size(); ++i) {
      if (joint_received_[i]) {
        out.seen_joint_names.push_back(cfg_.joint_names[i]);
      } else {
        out.missing_joint_names.push_back(cfg_.joint_names[i]);
      }
    }
    out.unknown_joint_names.assign(unknown_joint_names_.begin(), unknown_joint_names_.end());
    std::sort(out.unknown_joint_names.begin(), out.unknown_joint_names.end());
  }
  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    c_imu = imu_rx_count_;
  }
  {
    std::lock_guard<std::mutex> lock(depth_mutex_);
    c_depth = depth_rx_count_;
  }
  {
    std::lock_guard<std::mutex> lock(joy_mutex_);
    c_joy = joy_rx_count_;
  }

  struct TopicSpec {
    const char* key;
    std::string topic;
    uint64_t rx;
  };
  const std::vector<TopicSpec> specs = {
      {"leg_state", cfg_.leg_state_topic, c_leg},
      {"waist_state", cfg_.waist_state_topic, c_waist},
      {"arm_state", cfg_.arm_state_topic, c_arm},
      {"head_state", cfg_.head_state_topic, c_head},
      {"imu_state", cfg_.imu_topic, c_imu},
      {"depth_image", cfg_.depth_topic, c_depth},
      {"joy", cfg_.enable_joy ? cfg_.joy_topic : std::string(), c_joy},
  };

  for (const auto& s : specs) {
    TopicAuditEntry entry;
    entry.key = s.key;
    entry.topic = s.topic;
    entry.rx_count = s.rx;
    if (!s.topic.empty()) {
      const auto pubs = node_->get_publishers_info_by_topic(s.topic);
      entry.publishers.reserve(pubs.size());
      for (const auto& ep : pubs) {
        TopicEndpointSummary ep_sum;
        ep_sum.node_name = ep.node_name();
        ep_sum.node_namespace = ep.node_namespace();
        ep_sum.topic_type = ep.topic_type();
        ep_sum.reliability = reliability_to_string(ep.qos_profile().reliability());
        ep_sum.durability = durability_to_string(ep.qos_profile().durability());
        entry.publishers.push_back(std::move(ep_sum));
      }
    }
    out.topics.push_back(std::move(entry));
  }
  return out;
}

void SsrX2Controller::step(const std::vector<double>& positions) {
  if (positions.size() != cfg_.joint_names.size()) {
    throw std::invalid_argument("positions must match joint_names length");
  }
  for (double p : positions) {
    if (!std::isfinite(p)) {
      throw std::invalid_argument("positions must contain only finite values");
    }
  }
  std::lock_guard<std::mutex> lock(command_mutex_);
  if (shutdown_started_.load()) {
    throw std::runtime_error("SsrX2Controller is shut down");
  }
  const auto now = std::chrono::steady_clock::now();
  if (!cfg_.act) {
    latest_positions_ = positions;
    last_command_time_ = now;
    ++command_generation_;
    command_received_ = true;
    command_mode_ = CommandMode::POSITION;
    return;
  }
  if (command_received_ && command_mode_ == CommandMode::POSITION) {
    evaluate_safety_locked(now);
  }
  if (watchdog_tripped_) {
    throw std::runtime_error(
        "Safety watchdog is latched in DAMPING; call arm_position_control() before sending targets");
  }
  latest_positions_ = positions;
  last_command_time_ = now;
  ++command_generation_;
  command_received_ = true;
  command_mode_ = CommandMode::POSITION;
  if (safety_state_ == SafetyState::ACTIVE && context_ && context_->is_valid()) {
    publish_position_commands_locked();
  }
}

void SsrX2Controller::arm_position_control() {
  std::lock_guard<std::mutex> lock(command_mutex_);
  watchdog_tripped_ = false;
  safety_state_ = SafetyState::ACTIVE;
  safety_fault_ = SafetyFault::NONE;
  safety_state_since_ = std::chrono::steady_clock::now();
  state_recovery_confirmed_ = false;
  command_received_ = false;
  command_mode_ = CommandMode::IDLE;
}

void SsrX2Controller::set_passive() {
  std::lock_guard<std::mutex> lock(command_mutex_);
  if (!watchdog_tripped_) {
    safety_state_ = SafetyState::ACTIVE;
    safety_fault_ = SafetyFault::NONE;
    safety_state_since_ = std::chrono::steady_clock::now();
    state_recovery_confirmed_ = false;
  }
  command_mode_ = CommandMode::PASSIVE;
  command_received_ = true;
}

void SsrX2Controller::set_damping(double damping) {
  if (!std::isfinite(damping) || damping < 0.0) {
    throw std::invalid_argument("damping must be finite and non-negative");
  }
  std::lock_guard<std::mutex> lock(command_mutex_);
  if (!watchdog_tripped_) {
    safety_state_ = SafetyState::ACTIVE;
    safety_fault_ = SafetyFault::NONE;
    safety_state_since_ = std::chrono::steady_clock::now();
    state_recovery_confirmed_ = false;
  }
  mode_damping_ = damping;
  command_mode_ = CommandMode::DAMPING;
  command_received_ = true;
}

void SsrX2Controller::set_gains(
    const std::vector<double>& stiffness, const std::vector<double>& damping) {
  validate_gains(stiffness, damping, cfg_.joint_names.size());
  std::lock_guard<std::mutex> lock(command_mutex_);
  stiffness_ = stiffness;
  damping_ = damping;
}

void SsrX2Controller::stop_executor() {
  if (!executor_) return;
  executor_->cancel();
  if (!spin_thread_.joinable() || spin_thread_.get_id() == std::this_thread::get_id()) return;
  while (!spin_finished_.load()) {
    executor_->cancel();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  spin_thread_.join();
}

void SsrX2Controller::shutdown() {
  if (shutdown_started_.exchange(true)) {
    return;
  }
  publish_running_.store(false);
  if (publish_thread_.joinable() && publish_thread_.get_id() != std::this_thread::get_id()) {
    publish_thread_.join();
  }

  if (cfg_.act && context_ && context_->is_valid()) {
    std::lock_guard<std::mutex> lock(command_mutex_);
    command_mode_ = CommandMode::DAMPING;
    mode_damping_ = cfg_.shutdown_damping;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration<double>(cfg_.shutdown_publish_duration);
    const auto sleep_dur = std::chrono::duration<double>(cfg_.publish_dt);
    while (context_->is_valid()) {
      publish_damping_commands_locked();
      if (std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(sleep_dur);
    }
  }

  stop_executor();

  if (executor_ && node_) {
    try {
      executor_->remove_node(node_);
    } catch (...) {
    }
  }
  leg_sub_.reset();
  waist_sub_.reset();
  arm_sub_.reset();
  head_sub_.reset();
  imu_sub_.reset();
  depth_sub_.reset();
  joy_sub_.reset();
  leg_pub_.reset();
  waist_pub_.reset();
  arm_pub_.reset();
  head_pub_.reset();
  executor_.reset();
  node_.reset();

  if (context_ && context_->is_valid()) {
    try {
      context_->shutdown("ssr_x2_controller shutdown");
    } catch (...) {
    }
  }
  context_.reset();
}

void SsrX2Controller::on_joint_state(
    int group_id, const aimdk_msgs::msg::JointStateArray::ConstSharedPtr& msg) {
  if (!msg) return;
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(joint_mutex_);
  for (const auto& joint : msg->joints) {
    auto it = joint_index_.find(joint.name);
    if (it == joint_index_.end()) {
      if (!joint.name.empty()) {
        unknown_joint_names_.insert(joint.name);
      }
      continue;
    }
    if (!fits_float(joint.position) || !fits_float(joint.velocity) || !fits_float(joint.effort)) {
      if (node_) {
        RCLCPP_WARN_THROTTLE(
            node_->get_logger(), *node_->get_clock(), 2000,
            "Ignoring non-finite AimDK joint sample for %s", joint.name.c_str());
      }
      continue;
    }
    const size_t idx = it->second;
    q_[idx] = static_cast<float>(joint.position);
    dq_[idx] = static_cast<float>(joint.velocity);
    tau_est_[idx] = static_cast<float>(joint.effort);
    joint_received_[idx] = true;
    joint_update_times_[idx] = now;
  }
  if (group_id == 0) ++leg_rx_count_;
  else if (group_id == 1) ++waist_rx_count_;
  else if (group_id == 2) ++arm_rx_count_;
  else if (group_id == 3) ++head_rx_count_;
  ++joint_tick_;
}

void SsrX2Controller::on_imu(const sensor_msgs::msg::Imu::ConstSharedPtr& msg) {
  if (!msg) return;
  const auto now = std::chrono::steady_clock::now();
  const auto& o = msg->orientation;
  const auto& w = msg->angular_velocity;
  const auto& a = msg->linear_acceleration;
  const double norm = std::sqrt(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
  const bool valid =
      fits_float(o.x) && fits_float(o.y) && fits_float(o.z) && fits_float(o.w) &&
      fits_float(w.x) && fits_float(w.y) && fits_float(w.z) &&
      fits_float(a.x) && fits_float(a.y) && fits_float(a.z) &&
      std::isfinite(norm) && norm >= 1e-6;
  if (!valid) {
    if (node_) {
      RCLCPP_WARN_THROTTLE(
          node_->get_logger(), *node_->get_clock(), 2000,
          "Ignoring invalid AimDK IMU sample from %s", cfg_.imu_topic.c_str());
    }
    return;
  }

  std::lock_guard<std::mutex> lock(imu_mutex_);
  // Convert ROS (x, y, z, w) -> normalized MuJoCo [w, x, y, z]
  const double inv_norm = 1.0 / norm;
  quat_wxyz_[0] = static_cast<float>(o.w * inv_norm);
  quat_wxyz_[1] = static_cast<float>(o.x * inv_norm);
  quat_wxyz_[2] = static_cast<float>(o.y * inv_norm);
  quat_wxyz_[3] = static_cast<float>(o.z * inv_norm);
  ang_vel_[0] = static_cast<float>(w.x);
  ang_vel_[1] = static_cast<float>(w.y);
  ang_vel_[2] = static_cast<float>(w.z);
  lin_acc_[0] = static_cast<float>(a.x);
  lin_acc_[1] = static_cast<float>(a.y);
  lin_acc_[2] = static_cast<float>(a.z);
  imu_received_ = true;
  imu_update_time_ = now;
  ++imu_rx_count_;
}

void SsrX2Controller::on_depth(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  if (!msg) return;
  const auto now = std::chrono::steady_clock::now();
  double transport_ms = std::numeric_limits<double>::quiet_NaN();
  if (msg->header.stamp.sec > 1000000000) {
    const double now_wall_s =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const double stamp_s = static_cast<double>(msg->header.stamp.sec) +
                           static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
    transport_ms = (now_wall_s - stamp_s) * 1000.0;
  }
  std::lock_guard<std::mutex> lock(depth_mutex_);
  latest_depth_msg_ = msg;
  latest_depth_recv_time_ = now;
  latest_depth_transport_ms_ = transport_ms;
  ++depth_seq_;
  ++depth_rx_count_;
}

void SsrX2Controller::on_joy(const sensor_msgs::msg::Joy::ConstSharedPtr& msg) {
  if (!msg) return;
  JoySample sample;
  sample.stamp_sec = static_cast<int64_t>(msg->header.stamp.sec);
  sample.stamp_nanosec = msg->header.stamp.nanosec;
  sample.axes = msg->axes;
  sample.buttons = msg->buttons;

  std::lock_guard<std::mutex> lock(joy_mutex_);
  if (joy_samples_.size() >= cfg_.joy_queue_capacity) {
    joy_samples_.pop_front();
    ++joy_dropped_samples_;
  }
  joy_samples_.push_back(std::move(sample));
  joy_received_ = true;
  joy_last_recv_time_ = std::chrono::steady_clock::now();
  ++joy_rx_count_;
}

void SsrX2Controller::enter_hold_locked(
    SafetyFault fault, std::chrono::steady_clock::time_point now) {
  if (safety_state_ == SafetyState::DAMPING) return;
  if (safety_state_ == SafetyState::HOLD && safety_fault_ == fault) return;

  {
    std::lock_guard<std::mutex> state_lock(joint_mutex_);
    std::transform(
        q_.begin(), q_.end(), hold_positions_.begin(),
        [](float v) { return static_cast<double>(v); });
  }
  if (!std::all_of(hold_positions_.begin(), hold_positions_.end(),
                   [](double p) { return std::isfinite(p); })) {
    enter_damping_locked(SafetyFault::INVALID_STATE, now);
    return;
  }
  safety_state_ = SafetyState::HOLD;
  safety_fault_ = fault;
  safety_state_since_ = now;
  hold_command_generation_ = command_generation_;
  recovery_command_generation_ = command_generation_;
  state_recovery_confirmed_ = false;
  if (node_) {
    RCLCPP_WARN(node_->get_logger(), "SSR AimDK safety HOLD entered: %s", safety_fault_name(fault));
  }
}

void SsrX2Controller::enter_damping_locked(
    SafetyFault fault, std::chrono::steady_clock::time_point now) {
  if (safety_state_ == SafetyState::DAMPING) return;
  watchdog_tripped_ = true;
  command_mode_ = CommandMode::DAMPING;
  mode_damping_ = cfg_.shutdown_damping;
  safety_state_ = SafetyState::DAMPING;
  safety_fault_ = fault;
  safety_state_since_ = now;
  if (node_) {
    RCLCPP_ERROR(
        node_->get_logger(), "SSR AimDK safety DAMPING latched: %s", safety_fault_name(fault));
  }
}

void SsrX2Controller::evaluate_safety_locked(std::chrono::steady_clock::time_point now) {
  if (watchdog_tripped_ || command_mode_ != CommandMode::POSITION) {
    return;
  }

  const FreshnessReport hard_state = get_state_freshness_report(cfg_.state_damping_timeout);
  if (!hard_state.required_streams_fresh) {
    enter_damping_locked(SafetyFault::STATE_TIMEOUT, now);
    return;
  }

  const double cmd_age = std::chrono::duration<double>(now - last_command_time_).count();
  if (cmd_age > cfg_.command_damping_timeout) {
    enter_damping_locked(SafetyFault::COMMAND_TIMEOUT, now);
    return;
  }

  const FreshnessReport soft_state = get_state_freshness_report(cfg_.state_timeout);
  if (!soft_state.required_streams_fresh) {
    enter_hold_locked(SafetyFault::STATE_TIMEOUT, now);
    state_recovery_confirmed_ = false;
    recovery_command_generation_ = command_generation_;
    return;
  }
  if (cmd_age > cfg_.command_timeout) {
    enter_hold_locked(SafetyFault::COMMAND_TIMEOUT, now);
    return;
  }

  if (safety_state_ != SafetyState::HOLD) {
    return;
  }
  if (safety_fault_ == SafetyFault::STATE_TIMEOUT) {
    if (!state_recovery_confirmed_) {
      state_recovery_confirmed_ = true;
      recovery_command_generation_ = command_generation_;
      return;
    }
    if (command_generation_ <= recovery_command_generation_) {
      return;
    }
  } else if (command_generation_ <= hold_command_generation_) {
    return;
  }

  safety_state_ = SafetyState::ACTIVE;
  safety_fault_ = SafetyFault::NONE;
  safety_state_since_ = now;
  if (node_) {
    RCLCPP_INFO(node_->get_logger(), "SSR AimDK safety HOLD recovered after fresh command");
  }
}

void SsrX2Controller::publish_position_commands_locked() {
  publish_buffer(leg_cmd_, latest_positions_, stiffness_, damping_, leg_pub_);
  publish_buffer(waist_cmd_, latest_positions_, stiffness_, damping_, waist_pub_);
  publish_buffer(arm_cmd_, latest_positions_, stiffness_, damping_, arm_pub_);
  publish_buffer(head_cmd_, latest_positions_, stiffness_, damping_, head_pub_);
}

void SsrX2Controller::publish_hold_commands_locked() {
  publish_buffer(leg_cmd_, hold_positions_, stiffness_, damping_, leg_pub_);
  publish_buffer(waist_cmd_, hold_positions_, stiffness_, damping_, waist_pub_);
  publish_buffer(arm_cmd_, hold_positions_, stiffness_, damping_, arm_pub_);
  publish_buffer(head_cmd_, hold_positions_, stiffness_, damping_, head_pub_);
}

void SsrX2Controller::publish_passive_commands_locked() {
  publish_buffer(leg_cmd_, zero_commands_, zero_commands_, zero_commands_, leg_pub_);
  publish_buffer(waist_cmd_, zero_commands_, zero_commands_, zero_commands_, waist_pub_);
  publish_buffer(arm_cmd_, zero_commands_, zero_commands_, zero_commands_, arm_pub_);
  publish_buffer(head_cmd_, zero_commands_, zero_commands_, zero_commands_, head_pub_);
}

void SsrX2Controller::publish_damping_commands_locked() {
  const double kd =
      command_mode_ == CommandMode::DAMPING ? mode_damping_ : cfg_.shutdown_damping;
  std::fill(damping_commands_.begin(), damping_commands_.end(), kd);
  publish_buffer(leg_cmd_, zero_commands_, zero_commands_, damping_commands_, leg_pub_);
  publish_buffer(waist_cmd_, zero_commands_, zero_commands_, damping_commands_, waist_pub_);
  publish_buffer(arm_cmd_, zero_commands_, zero_commands_, damping_commands_, arm_pub_);
  publish_buffer(head_cmd_, zero_commands_, zero_commands_, damping_commands_, head_pub_);
}

void SsrX2Controller::publish_loop() {
  const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(cfg_.publish_dt));
  auto next_publish = std::chrono::steady_clock::now();

  while (publish_running_.load() && context_ && context_->is_valid()) {
    next_publish += period;
    const auto now = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      if (command_received_) {
        evaluate_safety_locked(now);
        if (command_mode_ == CommandMode::PASSIVE) {
          publish_passive_commands_locked();
        } else if (safety_state_ == SafetyState::DAMPING || command_mode_ == CommandMode::DAMPING) {
          publish_damping_commands_locked();
        } else if (safety_state_ == SafetyState::HOLD) {
          publish_hold_commands_locked();
        } else if (command_mode_ == CommandMode::POSITION) {
          publish_position_commands_locked();
        }
      }
    }
    const auto after = std::chrono::steady_clock::now();
    if (next_publish < after) {
      // Anti-burst pacing: never flood DDS back-to-back after OS preemption.
      next_publish = after;
    }
    std::this_thread::sleep_until(next_publish);
  }
}

}  // namespace ssr_x2
