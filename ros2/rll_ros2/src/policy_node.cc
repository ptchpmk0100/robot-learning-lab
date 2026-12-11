// policy_node: the learned policy and its controller as a ROS 2 node (I1).
//
// Answers every SimState with the JointCommand of the same (episode, step): the ONNX state policy v2 with chunk blending
// and the gripper controller (policy_core.hpp, verbatim vendor code), "hold" (keep the joints of the episode's first state)
// or "random:SEED" (uniform in the actuator ranges, one generator for the whole run). The decisions are the same as
// policy_v2_rollout's `rollout` mode, only the transport differs.
//
// ROS parameters: policy (MODEL.onnx | hold | random:SEED), controller_model (.mjb), params (PARAMS.txt), fault.
// fault (for testing that the parity check is not vacuous): none | drop-command (episode 0, step 5 gets no answer) |
// stale-command (every step after the first of an episode gets the previous step's command) |
// wrong-step (episode 0, step 5 is answered with step 6) | duplicate-command (episode 0, step 5 is answered twice).
#include <array>
#include <chrono>
#include <memory>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <stdexcept>
#include <string>
#include <thread>

#include "rll_interfaces/msg/joint_command.hpp"
#include "rll_interfaces/msg/sim_state.hpp"
#include "rll_ros2/policy_core.hpp"

using rll_interfaces::msg::JointCommand;
using rll_interfaces::msg::SimState;

class PolicyNode : public rclcpp::Node {
 public:
  PolicyNode() : Node("policy_node") {
    const std::string policy_name = declare_parameter<std::string>("policy", "");
    const std::string controller_path = declare_parameter<std::string>("controller_model", "");
    const std::string params_path = declare_parameter<std::string>("params", "");
    fault_ = declare_parameter<std::string>("fault", "none");
    minimum_command_subscribers_ = declare_parameter<int>("minimum_command_subscribers", 1);
    discovery_timeout_s_ = declare_parameter<double>("discovery_timeout_s", 30.0);
    if (policy_name.empty() || controller_path.empty() || params_path.empty())
      throw std::runtime_error("parameters policy, controller_model and params are required");
    if (fault_ != "none" && fault_ != "drop-command" && fault_ != "stale-command" && fault_ != "wrong-step" &&
        fault_ != "duplicate-command")
      throw std::runtime_error("unknown fault '" + fault_ + "'");
    if (minimum_command_subscribers_ < 1)
      throw std::runtime_error("minimum_command_subscribers must be at least 1");

    controller_model_ = load(controller_path);
    const Params p = read_params(params_path);
    hold_ = policy_name == "hold";
    random_ = policy_name.rfind("random:", 0) == 0;
    if (random_) {
      rng_.seed(std::stoull(policy_name.substr(7)));
      for (int i = 0; i < 6; ++i) {
        lo_[i] = controller_model_->actuator_ctrlrange[2 * i];
        hi_[i] = controller_model_->actuator_ctrlrange[2 * i + 1];
      }
    } else if (!hold_) {
      net_ = std::make_unique<OnnxNetwork>(policy_name, p.chunk);
      ctl_ = std::make_unique<GripperController>(controller_model_.get(), p);
      policy_ = std::make_unique<PolicyV2>(net_.get(), ctl_.get(), p);
    }
    // Endpoints are created last: once the bridge sees them, this node is ready to answer.
    const auto qos = rclcpp::QoS(rclcpp::KeepAll()).reliable();
    pub_ = create_publisher<JointCommand>("joint_command", qos);
    sub_ = create_subscription<SimState>("sim_state", qos, [this](const SimState::SharedPtr m) { on_state(*m); });
    RCLCPP_INFO(get_logger(), "policy_node ready: policy %s, fault %s", policy_name.c_str(), fault_.c_str());
  }

 private:
  void on_state(const SimState& s) {
    if (s.done) {
      rclcpp::shutdown();
      return;
    }
    if (s.reset) {
      if (policy_) policy_->reset();
      for (int i = 0; i < 6; ++i) start_[i] = s.qpos[i];
    }
    if (!subscribers_ready_) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(discovery_timeout_s_);
      while (pub_->get_subscription_count() < static_cast<size_t>(minimum_command_subscribers_)) {
        if (std::chrono::steady_clock::now() > deadline)
          throw std::runtime_error("the required joint_command subscribers did not appear on the graph");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      subscribers_ready_ = true;
    }
    std::array<double, 6> action;
    if (hold_) {
      action = start_;
    } else if (random_) {
      for (int i = 0; i < 6; ++i) {
        std::uniform_real_distribution<double> u(lo_[i], hi_[i]);
        action[i] = u(rng_);
      }
    } else {
      action = (*policy_)(s.qpos.data());
    }
    std::array<double, 6> send = action;
    if (fault_ == "stale-command" && !s.reset) send = previous_;
    previous_ = action;
    if (fault_ == "drop-command" && s.episode == 0 && s.step == 5) return;
    JointCommand c;
    c.episode = s.episode;
    c.step = s.step;
    c.ctrl = send;
    if (fault_ == "wrong-step" && s.episode == 0 && s.step == 5) c.step = s.step + 1;
    pub_->publish(c);
    if (fault_ == "duplicate-command" && s.episode == 0 && s.step == 5) pub_->publish(c);
  }

  std::string fault_;
  ModelPtr controller_model_{nullptr, mj_deleteModel};
  std::unique_ptr<OnnxNetwork> net_;
  std::unique_ptr<GripperController> ctl_;
  std::unique_ptr<PolicyV2> policy_;
  std::mt19937_64 rng_;
  bool hold_ = false, random_ = false;
  bool subscribers_ready_ = false;
  int minimum_command_subscribers_ = 1;
  double discovery_timeout_s_ = 30.0;
  std::array<double, 6> lo_{}, hi_{}, start_{}, previous_{};
  rclcpp::Publisher<JointCommand>::SharedPtr pub_;
  rclcpp::Subscription<SimState>::SharedPtr sub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    rclcpp::spin(std::make_shared<PolicyNode>());
  } catch (const std::exception& ex) {
    RCLCPP_ERROR(rclcpp::get_logger("policy_node"), "policy_node: %s", ex.what());
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
