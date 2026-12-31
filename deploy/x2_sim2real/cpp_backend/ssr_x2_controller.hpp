#pragma once

#include <aimdk_msgs/msg/joint_command_array.hpp>
#include <aimdk_msgs/msg/joint_state_array.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joy.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ssr_x2 {

struct ControllerConfig {
  bool act{true};
  std::string node_name{"ssr_x2_real_controller"};
  int domain_id{-1};  // < 0 inherits active ROS_DOMAIN_ID / DDS environment

  double control_dt{0.02};
  double publish_dt{0.002};
  double state_timeout{0.1};
  double state_damping_timeout{0.5};
  double command_timeout{0.1};
  double command_damping_timeout{0.5};
  double shutdown_damping{5.0};
  double shutdown_publish_duration{0.2};

  std::string leg_state_topic{"/aima/hal/joint/leg/state"};
  std::string waist_state_topic{"/aima/hal/joint/waist/state"};
  std::string arm_state_topic{"/aima/hal/joint/arm/state"};
  std::string head_state_topic{"/aima/hal/joint/head/state"};

  std::string leg_command_topic{"/aima/hal/joint/leg/command"};
  std::string waist_command_topic{"/aima/hal/joint/waist/command"};
  std::string arm_command_topic{"/aima/hal/joint/arm/command"};
  std::string head_command_topic{"/aima/hal/joint/head/command"};

  std::string imu_topic{"/aima/hal/imu/torso/state"};
  std::string depth_topic{"/aima/hal/sensor/rgbd_head_front/depth_image"};
  std::string joy_topic{"/joy"};

  int depth_target_size{36};
  float depth_near_clip{0.1f};
  float depth_far_clip{3.0f};
  bool rotate_depth_180{true};

  bool enable_joy{true};
  size_t joy_queue_capacity{64};

  // Internal 31-DoF order (Leg -> Waist -> Arm -> Head, right-first).
  std::vector<std::string> joint_names;
  // Per-topic AimDK HAL wire-order joint lists (matched to joint_names by name).
  std::vector<std::string> leg_joint_names;
  std::vector<std::string> waist_joint_names;
  std::vector<std::string> arm_joint_names;
  std::vector<std::string> head_joint_names;

  std::vector<double> stiffness;
  std::vector<double> damping;
};

struct DepthPreprocessResult {
  std::vector<float> norm;  // target_size * target_size float32 in [0, 1]
  float zero_invalid_ratio{1.0f};
  float valid_min_m{3.0f};
  float top_mean_m{3.0f};
  float bottom_mean_m{3.0f};
};

// Exact C++ Masked-Valid depth preprocessing matching ssr_mjlab.sim2sim.depth.preprocess_depth_image.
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
    bool rotate_180);

struct JoySample {
  int64_t stamp_sec{0};
  uint32_t stamp_nanosec{0};
  std::vector<float> axes;
  std::vector<int32_t> buttons;
};

struct JoyPollResult {
  std::vector<JoySample> samples;
  bool has_received{false};
  double age_s{std::numeric_limits<double>::infinity()};
  uint64_t dropped_samples{0};
};

struct FreshnessReport {
  bool required_streams_fresh{false};
  bool imu_received{false};
  std::optional<double> imu_age_sec;
  std::vector<std::string> missing_joint_names;
  std::vector<std::string> stale_joint_names;
  std::map<std::string, double> joint_age_sec;
  std::vector<std::string> reasons;
};

enum class CommandMode { IDLE, POSITION, PASSIVE, DAMPING };
enum class SafetyState { ACTIVE, HOLD, DAMPING };
enum class SafetyFault { NONE, COMMAND_TIMEOUT, STATE_TIMEOUT, INVALID_STATE };

struct SafetyStatus {
  std::string state{"ACTIVE"};
  std::string fault{"NONE"};
  bool latched{false};
  std::string command_mode{"IDLE"};
  std::optional<double> command_age_sec;
  double state_age_sec{0.0};
};

struct RobotSnapshot {
  uint64_t tick{0};
  std::vector<float> q;
  std::vector<float> dq;
  std::vector<float> tau_est;
  std::vector<double> joint_age_sec;
  std::array<float, 4> quat_wxyz{{1.0f, 0.0f, 0.0f, 0.0f}};
  std::array<float, 3> ang_vel{{0.0f, 0.0f, 0.0f}};
  std::array<float, 3> lin_acc{{0.0f, 0.0f, 0.0f}};

  bool has_imu{false};
  bool all_joints_received{false};
  double imu_age_sec{std::numeric_limits<double>::infinity()};
  double max_joint_age_sec{std::numeric_limits<double>::infinity()};

  bool has_depth{false};
  bool depth_valid{false};
  bool depth_was_new{false};
  uint64_t depth_seq{0};
  uint64_t depth_rx_count{0};
  uint64_t depth_decode_errors{0};
  double depth_age_sec{std::numeric_limits<double>::infinity()};
  double depth_transport_ms{std::numeric_limits<double>::quiet_NaN()};
  double cpp_depth_ms{0.0};
  double cpp_snapshot_ms{0.0};
  std::vector<float> depth_norm;
  float depth_zero_invalid_ratio{1.0f};
  float depth_valid_min_m{3.0f};
  float depth_top_mean_m{3.0f};
  float depth_bottom_mean_m{3.0f};
  int depth_width{0};
  int depth_height{0};
  std::string depth_encoding;
  std::string depth_error;

  uint64_t imu_rx_count{0};
  uint64_t leg_rx_count{0};
  uint64_t waist_rx_count{0};
  uint64_t arm_rx_count{0};
  uint64_t head_rx_count{0};
  uint64_t joy_rx_count{0};

  SafetyStatus safety;
};

struct TopicEndpointSummary {
  std::string node_name;
  std::string node_namespace;
  std::string topic_type;
  std::string reliability;
  std::string durability;
};

struct TopicAuditEntry {
  std::string key;
  std::string topic;
  uint64_t rx_count{0};
  std::vector<TopicEndpointSummary> publishers;
};

struct TopicAuditResult {
  std::vector<TopicAuditEntry> topics;
  std::vector<std::string> seen_joint_names;
  std::vector<std::string> missing_joint_names;
  std::vector<std::string> unknown_joint_names;
};

class SsrX2Controller {
 public:
  explicit SsrX2Controller(const ControllerConfig& cfg);
  ~SsrX2Controller();

  SsrX2Controller(const SsrX2Controller&) = delete;
  SsrX2Controller& operator=(const SsrX2Controller&) = delete;

  bool self_check(double timeout_sec = 2.0);
  bool state_is_fresh(double timeout_sec);
  FreshnessReport get_state_freshness_report(double timeout_sec);
  SafetyStatus get_safety_status();
  RobotSnapshot snapshot();
  JoyPollResult poll_joy();
  TopicAuditResult audit_topics();

  void step(const std::vector<double>& positions);
  void arm_position_control();
  void set_passive();
  void set_damping(double damping);
  void set_gains(const std::vector<double>& stiffness, const std::vector<double>& damping);
  void shutdown();

  bool is_act_enabled() const { return cfg_.act; }
  const std::vector<std::string>& joint_names() const { return cfg_.joint_names; }

 private:
  struct CommandBuffer {
    std::vector<size_t> indices;
    aimdk_msgs::msg::JointCommandArray message;
  };

  ControllerConfig cfg_;
  std::shared_ptr<rclcpp::Context> context_;
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<rclcpp::executors::MultiThreadedExecutor> executor_;
  rclcpp::CallbackGroup::SharedPtr joint_callback_group_;
  rclcpp::CallbackGroup::SharedPtr imu_callback_group_;
  rclcpp::CallbackGroup::SharedPtr depth_callback_group_;
  rclcpp::CallbackGroup::SharedPtr joy_callback_group_;

  std::thread spin_thread_;
  std::atomic<bool> spin_finished_{false};
  std::thread publish_thread_;
  std::atomic<bool> publish_running_{false};
  std::atomic<bool> shutdown_started_{false};

  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr leg_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr waist_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr arm_sub_;
  rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr head_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_sub_;

  rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr leg_pub_;
  rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr waist_pub_;
  rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr arm_pub_;
  rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr head_pub_;

  CommandBuffer leg_cmd_;
  CommandBuffer waist_cmd_;
  CommandBuffer arm_cmd_;
  CommandBuffer head_cmd_;

  std::unordered_map<std::string, size_t> joint_index_;

  // Joint state protected by joint_mutex_
  std::mutex joint_mutex_;
  uint64_t joint_tick_{0};
  std::vector<float> q_;
  std::vector<float> dq_;
  std::vector<float> tau_est_;
  std::vector<bool> joint_received_;
  std::vector<std::chrono::steady_clock::time_point> joint_update_times_;
  std::unordered_set<std::string> unknown_joint_names_;
  uint64_t leg_rx_count_{0};
  uint64_t waist_rx_count_{0};
  uint64_t arm_rx_count_{0};
  uint64_t head_rx_count_{0};

  // IMU state protected by imu_mutex_
  std::mutex imu_mutex_;
  bool imu_received_{false};
  std::chrono::steady_clock::time_point imu_update_time_{};
  std::array<float, 4> quat_wxyz_{{1.0f, 0.0f, 0.0f, 0.0f}};
  std::array<float, 3> ang_vel_{{0.0f, 0.0f, 0.0f}};
  std::array<float, 3> lin_acc_{{0.0f, 0.0f, 0.0f}};
  uint64_t imu_rx_count_{0};

  // Depth state protected by depth_mutex_
  std::mutex depth_mutex_;
  sensor_msgs::msg::Image::ConstSharedPtr latest_depth_msg_;
  std::chrono::steady_clock::time_point latest_depth_recv_time_{};
  double latest_depth_transport_ms_{std::numeric_limits<double>::quiet_NaN()};
  uint64_t depth_seq_{0};
  uint64_t depth_rx_count_{0};
  uint64_t depth_decode_errors_{0};

  // Snapshot-side depth cache protected by depth_cache_mutex_
  std::mutex depth_cache_mutex_;
  uint64_t last_seen_depth_seq_{0};
  uint64_t last_processed_depth_seq_{0};
  bool cached_depth_valid_{false};
  std::chrono::steady_clock::time_point last_valid_depth_recv_time_{};
  std::vector<float> cached_depth_norm_;
  float cached_zero_invalid_ratio_{1.0f};
  float cached_valid_min_m_{3.0f};
  float cached_top_mean_m_{3.0f};
  float cached_bottom_mean_m_{3.0f};

  // Joy FIFO queue protected by joy_mutex_
  std::mutex joy_mutex_;
  std::deque<JoySample> joy_samples_;
  bool joy_received_{false};
  std::chrono::steady_clock::time_point joy_last_recv_time_{};
  uint64_t joy_rx_count_{0};
  uint64_t joy_dropped_samples_{0};

  // Command & safety state protected by command_mutex_
  std::mutex command_mutex_;
  std::vector<double> stiffness_;
  std::vector<double> damping_;
  std::vector<double> latest_positions_;
  std::vector<double> hold_positions_;
  std::vector<double> zero_commands_;
  std::vector<double> damping_commands_;
  std::chrono::steady_clock::time_point last_command_time_{};
  bool command_received_{false};
  CommandMode command_mode_{CommandMode::IDLE};
  double mode_damping_{5.0};
  bool watchdog_tripped_{false};
  SafetyState safety_state_{SafetyState::ACTIVE};
  SafetyFault safety_fault_{SafetyFault::NONE};
  std::chrono::steady_clock::time_point safety_state_since_{};
  uint64_t command_generation_{0};
  uint64_t hold_command_generation_{0};
  uint64_t recovery_command_generation_{0};
  bool state_recovery_confirmed_{false};

  void on_joint_state(int group_id, const aimdk_msgs::msg::JointStateArray::ConstSharedPtr& msg);
  void on_imu(const sensor_msgs::msg::Imu::ConstSharedPtr& msg);
  void on_depth(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void on_joy(const sensor_msgs::msg::Joy::ConstSharedPtr& msg);

  void initialize_command_buffer(CommandBuffer& buf, const std::vector<std::string>& names);
  static void update_command_buffer(
      CommandBuffer& buf,
      const std::vector<double>& positions,
      const std::vector<double>& stiffness,
      const std::vector<double>& damping);
  void publish_buffer(
      CommandBuffer& buf,
      const std::vector<double>& positions,
      const std::vector<double>& stiffness,
      const std::vector<double>& damping,
      const rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr& pub);

  void evaluate_safety_locked(std::chrono::steady_clock::time_point now);
  void enter_hold_locked(SafetyFault fault, std::chrono::steady_clock::time_point now);
  void enter_damping_locked(SafetyFault fault, std::chrono::steady_clock::time_point now);
  SafetyStatus build_safety_status_locked(std::chrono::steady_clock::time_point now) const;

  void publish_loop();
  void publish_position_commands_locked();
  void publish_hold_commands_locked();
  void publish_passive_commands_locked();
  void publish_damping_commands_locked();
  void stop_executor();
};

}  // namespace ssr_x2
