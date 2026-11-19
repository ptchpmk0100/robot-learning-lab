# What the simulator bridge ("hardware") publishes before every control step.
# episode: index of the episode in this run; step: control step inside it, counting from 0.
# reset: true on step 0 of an episode (the policy node resets its chunk memory).
# done: true once, after the last episode: nothing follows, the policy node shuts down.
# qpos: 6 joint positions (shoulder_pan .. wrist_roll, gripper) then the cube pose (x y z qw qx qy qz).
int64 episode
int64 step
bool reset
bool done
float64[13] qpos
