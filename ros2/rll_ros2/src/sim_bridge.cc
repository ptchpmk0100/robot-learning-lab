// sim_bridge: the simulator as "hardware", in lock step with the policy node (I1).
//
// For every control step of every episode it publishes a SimState (6 joints and the cube pose), blocks until the
// JointCommand carrying the same (episode, step) arrives, applies it and steps the simulation exactly as the vendor
// rollout does (sim.h: clip to the actuator range, `substeps` physics steps, success hold counter). A command that does not
// arrive within step_timeout_s, or that carries other ids, ends the run with an error: no retry, no skipping.
// Episodes, scene and results use the file formats of the vendor rollout (policy_v2_rollout), so the same inputs give the
// same results file and the two can be compared line by line.
//
// ROS parameters: scene (.mjb), episodes (EPISODES.txt), results (written), step_timeout_s, discovery_timeout_s.
// `<results>.status` is written last: `ok`, or `error: <reason>` for any failure above (`ros2 launch` exits 0 even when a
// node dies, so the status file is how a failed run is told from a finished one).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <stdexcept>
#include <string>
#include <thread>

#include "rll_interfaces/msg/joint_command.hpp"
#include "rll_interfaces/msg/sim_state.hpp"
#include "sim.h"

using rll_interfaces::msg::JointCommand;
using rll_interfaces::msg::SimState;
using Clock = std::chrono::steady_clock;

namespace {

rclcpp::QoS lock_step_qos() { return rclcpp::QoS(rclcpp::KeepAll()).reliable(); }

void write_status(const std::string& path, const std::string& text) {
  if (path.empty()) return;
  std::ofstream(path) << text << "\n";
}

int run(const std::shared_ptr<rclcpp::Node>& node, std::string& status_path) {
  const std::string scene = node->declare_parameter<std::string>("scene", "");
  const std::string episodes_path = node->declare_parameter<std::string>("episodes", "");
  const std::string results_path = node->declare_parameter<std::string>("results", "");
  const double step_timeout = node->declare_parameter<double>("step_timeout_s", 10.0);
  const double discovery_timeout = node->declare_parameter<double>("discovery_timeout_s", 30.0);
  const int minimum_state_subscribers = node->declare_parameter<int>("minimum_state_subscribers", 1);
  if (scene.empty() || episodes_path.empty() || results_path.empty())
    throw std::runtime_error("parameters scene, episodes and results are required");
  if (minimum_state_subscribers < 1)
    throw std::runtime_error("minimum_state_subscribers must be at least 1");
  status_path = results_path + ".status";   // `ok` after the last episode, else `error: <reason>` (see main)

  mjModel* model = mj_loadModel(scene.c_str(), nullptr);
  if (!model) throw std::runtime_error("cannot load model " + scene);
  std::ifstream in(episodes_path);
  if (!in) throw std::runtime_error("cannot read " + episodes_path);
  sim::Config c;
  int max_steps = 0;
  sim::expect(in, "home");
  for (double& h : c.home) in >> h;
  sim::expect(in, "cube_half"); in >> c.cube_half;
  sim::expect(in, "lift_threshold"); in >> c.lift_threshold;
  sim::expect(in, "hold_steps"); in >> c.hold_steps;
  sim::expect(in, "substeps"); in >> c.substeps;
  sim::expect(in, "max_steps"); in >> max_steps;
  sim::expect(in, "episodes"); in >> c.episodes;
  std::ofstream out(results_path);
  if (!out) throw std::runtime_error("cannot write " + results_path);

  auto state_pub = node->create_publisher<SimState>("sim_state", lock_step_qos());
  std::optional<JointCommand> inbox;
  int unexpected = 0;
  auto cmd_sub = node->create_subscription<JointCommand>("joint_command", lock_step_qos(),
                                                         [&](const JointCommand::SharedPtr msg) {
                                                           if (inbox) ++unexpected;   // a second answer to one state
                                                           inbox = *msg;
                                                         });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);

  // Wait until the policy node is on the graph both ways, so step 0 cannot be lost.
  const auto discovery_deadline = Clock::now() + std::chrono::duration<double>(discovery_timeout);
  while (state_pub->get_subscription_count() < static_cast<size_t>(minimum_state_subscribers) ||
         cmd_sub->get_publisher_count() < 1) {
    if (Clock::now() > discovery_deadline) throw std::runtime_error("the policy node did not appear on the graph");
    exec.spin_some(std::chrono::milliseconds(20));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  sim::Rollout r(model, c);
  for (int e = 0; e < c.episodes; ++e) {
    long seed;
    double x, y;
    sim::expect(in, "episode");
    in >> seed >> x >> y;
    if (!in) throw std::runtime_error("bad episode line");
    r.reset(x, y);
    int steps = 0;
    for (; steps < max_steps; ++steps) {
      SimState s;
      s.episode = e;
      s.step = steps;
      s.reset = steps == 0;
      s.done = false;
      r.observation(s.qpos.data());
      inbox.reset();
      state_pub->publish(s);
      const auto deadline = Clock::now() + std::chrono::duration<double>(step_timeout);
      while (!inbox) {
        if (Clock::now() > deadline)
          throw std::runtime_error("no command for episode " + std::to_string(e) + " step " + std::to_string(steps) +
                                   " within " + std::to_string(step_timeout) + " s");
        exec.spin_once(std::chrono::milliseconds(50));
      }
      if (inbox->episode != e || inbox->step != steps)
        throw std::runtime_error("lock step broken: expected (" + std::to_string(e) + ", " + std::to_string(steps) +
                                 "), got (" + std::to_string(inbox->episode) + ", " + std::to_string(inbox->step) + ")");
      exec.spin_some(std::chrono::milliseconds(0));   // collect anything else already queued
      if (unexpected) throw std::runtime_error("more than one command for episode " + std::to_string(e) + " step " +
                                               std::to_string(steps));
      r.step(inbox->ctrl.data());
      if (r.succeeded()) { ++steps; break; }
    }
    char line[200];
    std::snprintf(line, sizeof line, "%ld %d %.17g %.17g %d\n", seed, r.succeeded() ? 1 : 0, r.cube_z(),
                  r.lift_height(), steps);
    out << line;
    out.flush();
  }
  SimState end;
  end.episode = c.episodes;
  end.done = true;
  state_pub->publish(end);
  // Let the policy node see `done` and leave the graph first, so the launch shuts down a finished graph, not a live one.
  const auto leave_deadline = Clock::now() + std::chrono::seconds(5);
  while (state_pub->get_subscription_count() > 0 && Clock::now() < leave_deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  RCLCPP_INFO(node->get_logger(), "sim_bridge: %d episodes finished", c.episodes);
  mj_deleteModel(model);
  write_status(status_path, "ok");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = 1;
  std::string status_path;
  try {
    code = run(std::make_shared<rclcpp::Node>("sim_bridge"), status_path);
  } catch (const std::exception& ex) {
    RCLCPP_ERROR(rclcpp::get_logger("sim_bridge"), "sim_bridge: %s", ex.what());
    write_status(status_path, std::string("error: ") + ex.what());   // `ros2 launch` itself exits 0 when a node dies
  }
  rclcpp::shutdown();
  return code;
}
