// Zero-NumPy-C-API pybind11 wrapper for SsrX2Controller.
// All array payloads transfer via py::bytes / Python Buffer Protocol, making this
// extension ABI-immune across NumPy 1.x / 2.x and all pybind11 versions.

#include "ssr_x2_controller.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

py::dict snapshot_to_dict(const ssr_x2::RobotSnapshot& s) {
  py::dict out;
  out["tick"] = s.tick;
  out["q_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.q.data()), sizeof(float) * s.q.size());
  out["dq_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.dq.data()), sizeof(float) * s.dq.size());
  out["tau_est_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.tau_est.data()), sizeof(float) * s.tau_est.size());
  out["joint_age_sec"] = s.joint_age_sec;

  out["quat_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.quat_wxyz.data()), sizeof(float) * s.quat_wxyz.size());
  out["ang_vel_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.ang_vel.data()), sizeof(float) * s.ang_vel.size());
  out["lin_acc_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.lin_acc.data()), sizeof(float) * s.lin_acc.size());

  out["has_imu"] = s.has_imu;
  out["all_joints_received"] = s.all_joints_received;
  out["imu_age_sec"] = s.imu_age_sec;
  out["max_joint_age_sec"] = s.max_joint_age_sec;

  out["has_depth"] = s.has_depth;
  out["depth_valid"] = s.depth_valid;
  out["depth_was_new"] = s.depth_was_new;
  out["depth_seq"] = s.depth_seq;
  out["depth_rx_count"] = s.depth_rx_count;
  out["depth_decode_errors"] = s.depth_decode_errors;
  out["depth_age_sec"] = s.depth_age_sec;
  out["depth_transport_ms"] = s.depth_transport_ms;
  out["cpp_depth_ms"] = s.cpp_depth_ms;
  out["cpp_snapshot_ms"] = s.cpp_snapshot_ms;
  out["depth_norm_bytes"] = py::bytes(
      reinterpret_cast<const char*>(s.depth_norm.data()), sizeof(float) * s.depth_norm.size());
  out["depth_zero_invalid_ratio"] = s.depth_zero_invalid_ratio;
  out["depth_valid_min_m"] = s.depth_valid_min_m;
  out["depth_top_mean_m"] = s.depth_top_mean_m;
  out["depth_bottom_mean_m"] = s.depth_bottom_mean_m;
  out["depth_width"] = s.depth_width;
  out["depth_height"] = s.depth_height;
  out["depth_encoding"] = s.depth_encoding;
  out["depth_error"] = s.depth_error;

  out["imu_rx_count"] = s.imu_rx_count;
  out["leg_rx_count"] = s.leg_rx_count;
  out["waist_rx_count"] = s.waist_rx_count;
  out["arm_rx_count"] = s.arm_rx_count;
  out["head_rx_count"] = s.head_rx_count;
  out["joy_rx_count"] = s.joy_rx_count;

  py::dict safety;
  safety["state"] = s.safety.state;
  safety["fault"] = s.safety.fault;
  safety["latched"] = s.safety.latched;
  safety["command_mode"] = s.safety.command_mode;
  safety["command_age_sec"] = s.safety.command_age_sec;
  safety["state_age_sec"] = s.safety.state_age_sec;
  out["safety"] = std::move(safety);
  return out;
}

py::dict audit_to_dict(const ssr_x2::TopicAuditResult& audit) {
  py::dict topics;
  for (const auto& entry : audit.topics) {
    py::dict td;
    td["topic"] = entry.topic;
    td["rx_count"] = entry.rx_count;
    td["publisher_count"] = entry.publishers.size();
    py::list pubs;
    for (const auto& ep : entry.publishers) {
      py::dict pd;
      pd["node_name"] = ep.node_name;
      pd["node_namespace"] = ep.node_namespace;
      pd["topic_type"] = ep.topic_type;
      pd["reliability"] = ep.reliability;
      pd["durability"] = ep.durability;
      pubs.append(std::move(pd));
    }
    td["publishers"] = std::move(pubs);
    topics[py::str(entry.key)] = std::move(td);
  }
  py::dict out;
  out["topics"] = std::move(topics);
  out["seen_joint_names"] = audit.seen_joint_names;
  out["missing_joint_names"] = audit.missing_joint_names;
  out["unknown_joint_names"] = audit.unknown_joint_names;
  return out;
}

py::dict preprocess_depth_cpp_py(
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
  ssr_x2::DepthPreprocessResult res;
  {
    py::gil_scoped_release release;
    res = ssr_x2::preprocess_depth_core(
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
  out["depth_norm_bytes"] = py::bytes(
      reinterpret_cast<const char*>(res.norm.data()), sizeof(float) * res.norm.size());
  out["zero_invalid_ratio"] = res.zero_invalid_ratio;
  out["valid_min_m"] = res.valid_min_m;
  out["top_mean_m"] = res.top_mean_m;
  out["bottom_mean_m"] = res.bottom_mean_m;
  return out;
}

}  // namespace

PYBIND11_MODULE(_ssr_x2_real, m) {
  m.doc() = "Native C++17 rclcpp + AimDK + Depth + Joy real-robot backend for AgiBot X2 Ultra SSR";

  py::class_<ssr_x2::ControllerConfig>(m, "ControllerConfig")
      .def(py::init<>())
      .def_readwrite("act", &ssr_x2::ControllerConfig::act)
      .def_readwrite("node_name", &ssr_x2::ControllerConfig::node_name)
      .def_readwrite("domain_id", &ssr_x2::ControllerConfig::domain_id)
      .def_readwrite("control_dt", &ssr_x2::ControllerConfig::control_dt)
      .def_readwrite("publish_dt", &ssr_x2::ControllerConfig::publish_dt)
      .def_readwrite("state_timeout", &ssr_x2::ControllerConfig::state_timeout)
      .def_readwrite("state_damping_timeout", &ssr_x2::ControllerConfig::state_damping_timeout)
      .def_readwrite("command_timeout", &ssr_x2::ControllerConfig::command_timeout)
      .def_readwrite("command_damping_timeout", &ssr_x2::ControllerConfig::command_damping_timeout)
      .def_readwrite("shutdown_damping", &ssr_x2::ControllerConfig::shutdown_damping)
      .def_readwrite("shutdown_publish_duration", &ssr_x2::ControllerConfig::shutdown_publish_duration)
      .def_readwrite("leg_state_topic", &ssr_x2::ControllerConfig::leg_state_topic)
      .def_readwrite("waist_state_topic", &ssr_x2::ControllerConfig::waist_state_topic)
      .def_readwrite("arm_state_topic", &ssr_x2::ControllerConfig::arm_state_topic)
      .def_readwrite("head_state_topic", &ssr_x2::ControllerConfig::head_state_topic)
      .def_readwrite("leg_command_topic", &ssr_x2::ControllerConfig::leg_command_topic)
      .def_readwrite("waist_command_topic", &ssr_x2::ControllerConfig::waist_command_topic)
      .def_readwrite("arm_command_topic", &ssr_x2::ControllerConfig::arm_command_topic)
      .def_readwrite("head_command_topic", &ssr_x2::ControllerConfig::head_command_topic)
      .def_readwrite("imu_topic", &ssr_x2::ControllerConfig::imu_topic)
      .def_readwrite("depth_topic", &ssr_x2::ControllerConfig::depth_topic)
      .def_readwrite("joy_topic", &ssr_x2::ControllerConfig::joy_topic)
      .def_readwrite("depth_target_size", &ssr_x2::ControllerConfig::depth_target_size)
      .def_readwrite("depth_near_clip", &ssr_x2::ControllerConfig::depth_near_clip)
      .def_readwrite("depth_far_clip", &ssr_x2::ControllerConfig::depth_far_clip)
      .def_readwrite("rotate_depth_180", &ssr_x2::ControllerConfig::rotate_depth_180)
      .def_readwrite("enable_joy", &ssr_x2::ControllerConfig::enable_joy)
      .def_readwrite("joy_queue_capacity", &ssr_x2::ControllerConfig::joy_queue_capacity)
      .def_readwrite("joint_names", &ssr_x2::ControllerConfig::joint_names)
      .def_readwrite("leg_joint_names", &ssr_x2::ControllerConfig::leg_joint_names)
      .def_readwrite("waist_joint_names", &ssr_x2::ControllerConfig::waist_joint_names)
      .def_readwrite("arm_joint_names", &ssr_x2::ControllerConfig::arm_joint_names)
      .def_readwrite("head_joint_names", &ssr_x2::ControllerConfig::head_joint_names)
      .def_readwrite("stiffness", &ssr_x2::ControllerConfig::stiffness)
      .def_readwrite("damping", &ssr_x2::ControllerConfig::damping);

  py::class_<ssr_x2::JoySample>(m, "JoySample")
      .def_readonly("stamp_sec", &ssr_x2::JoySample::stamp_sec)
      .def_readonly("stamp_nanosec", &ssr_x2::JoySample::stamp_nanosec)
      .def_readonly("axes", &ssr_x2::JoySample::axes)
      .def_readonly("buttons", &ssr_x2::JoySample::buttons);

  py::class_<ssr_x2::JoyPollResult>(m, "JoyPollResult")
      .def_readonly("samples", &ssr_x2::JoyPollResult::samples)
      .def_readonly("has_received", &ssr_x2::JoyPollResult::has_received)
      .def_readonly("age_s", &ssr_x2::JoyPollResult::age_s)
      .def_readonly("dropped_samples", &ssr_x2::JoyPollResult::dropped_samples);

  py::class_<ssr_x2::FreshnessReport>(m, "FreshnessReport")
      .def_readonly("required_streams_fresh", &ssr_x2::FreshnessReport::required_streams_fresh)
      .def_readonly("imu_received", &ssr_x2::FreshnessReport::imu_received)
      .def_readonly("imu_age_sec", &ssr_x2::FreshnessReport::imu_age_sec)
      .def_readonly("missing_joint_names", &ssr_x2::FreshnessReport::missing_joint_names)
      .def_readonly("stale_joint_names", &ssr_x2::FreshnessReport::stale_joint_names)
      .def_readonly("joint_age_sec", &ssr_x2::FreshnessReport::joint_age_sec)
      .def_readonly("reasons", &ssr_x2::FreshnessReport::reasons);

  py::class_<ssr_x2::SafetyStatus>(m, "SafetyStatus")
      .def_readonly("state", &ssr_x2::SafetyStatus::state)
      .def_readonly("fault", &ssr_x2::SafetyStatus::fault)
      .def_readonly("latched", &ssr_x2::SafetyStatus::latched)
      .def_readonly("command_mode", &ssr_x2::SafetyStatus::command_mode)
      .def_readonly("command_age_sec", &ssr_x2::SafetyStatus::command_age_sec)
      .def_readonly("state_age_sec", &ssr_x2::SafetyStatus::state_age_sec);

  py::class_<ssr_x2::SsrX2Controller>(m, "SsrX2Controller")
      .def(py::init<const ssr_x2::ControllerConfig&>(), py::arg("config"))
      .def("self_check",
           &ssr_x2::SsrX2Controller::self_check,
           py::arg("timeout_sec") = 2.0,
           py::call_guard<py::gil_scoped_release>())
      .def("state_is_fresh",
           &ssr_x2::SsrX2Controller::state_is_fresh,
           py::arg("timeout_sec"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_state_freshness_report",
           &ssr_x2::SsrX2Controller::get_state_freshness_report,
           py::arg("timeout_sec"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_safety_status",
           &ssr_x2::SsrX2Controller::get_safety_status,
           py::call_guard<py::gil_scoped_release>())
      .def("snapshot",
           [](ssr_x2::SsrX2Controller& self) {
             ssr_x2::RobotSnapshot snap;
             {
               py::gil_scoped_release release;
               snap = self.snapshot();
             }
             return snapshot_to_dict(snap);
           })
      .def("poll_joy",
           &ssr_x2::SsrX2Controller::poll_joy,
           py::call_guard<py::gil_scoped_release>())
      .def("audit_topics",
           [](ssr_x2::SsrX2Controller& self) {
             ssr_x2::TopicAuditResult audit;
             {
               py::gil_scoped_release release;
               audit = self.audit_topics();
             }
             return audit_to_dict(audit);
           })
      .def("step",
           &ssr_x2::SsrX2Controller::step,
           py::arg("positions"),
           py::call_guard<py::gil_scoped_release>())
      .def("arm_position_control",
           &ssr_x2::SsrX2Controller::arm_position_control,
           py::call_guard<py::gil_scoped_release>())
      .def("set_passive",
           &ssr_x2::SsrX2Controller::set_passive,
           py::call_guard<py::gil_scoped_release>())
      .def("set_damping",
           &ssr_x2::SsrX2Controller::set_damping,
           py::arg("damping"),
           py::call_guard<py::gil_scoped_release>())
      .def("set_gains",
           &ssr_x2::SsrX2Controller::set_gains,
           py::arg("stiffness"),
           py::arg("damping"),
           py::call_guard<py::gil_scoped_release>())
      .def("shutdown",
           &ssr_x2::SsrX2Controller::shutdown,
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("act", &ssr_x2::SsrX2Controller::is_act_enabled)
      .def_property_readonly("joint_names", &ssr_x2::SsrX2Controller::joint_names)
      .def("__enter__",
           [](ssr_x2::SsrX2Controller& self) -> ssr_x2::SsrX2Controller& { return self; },
           py::return_value_policy::reference_internal)
      .def("__exit__",
           [](ssr_x2::SsrX2Controller& self, py::object, py::object, py::object) {
             py::gil_scoped_release release;
             self.shutdown();
           });

  m.def("preprocess_depth_cpp",
        &preprocess_depth_cpp_py,
        py::arg("buffer"),
        py::arg("height"),
        py::arg("width"),
        py::arg("step") = 0,
        py::arg("encoding") = "16UC1",
        py::arg("is_bigendian") = false,
        py::arg("target_size") = 36,
        py::arg("near_clip") = 0.1f,
        py::arg("far_clip") = 3.0f,
        py::arg("rotate_180") = true);
}
