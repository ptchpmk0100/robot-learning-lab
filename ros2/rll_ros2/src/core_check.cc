// core_check: the policy core on its own, with the command line of the vendor rollout's `infer` and `controller`
// modes (policy_v2_rollout infer MODEL OBS OUT; policy_v2_rollout controller CONTROLLER.mjb PARAMS CASES OUT), so
// the same Python helpers can run the vendor executable and this one on the same inputs and compare the numbers.
#include <iostream>

#include "rll_ros2/policy_core.hpp"

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "infer" && argc == 5) return infer(argv[2], argv[3], argv[4]);
    if (mode == "controller" && argc == 6) return controller(argv[2], argv[3], argv[4], argv[5]);
    std::cerr << "usage: core_check infer MODEL.onnx OBS.txt OUT.txt\n"
                 "       core_check controller CONTROLLER.mjb PARAMS.txt CASES.txt OUT.txt\n";
    return 2;
  } catch (const std::exception& ex) {
    std::cerr << "core_check: " << ex.what() << "\n";
    return 1;
  }
}
