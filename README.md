# Humanoid Football-Kicking Robot

AI for Robotics final project. A fixed-base humanoid that detects a ball and goal with a camera,
computes leg joint angles with FK/IK, and kicks autonomously (ROS 2).

## Folders
| Folder | What | Owner |
|---|---|---|
| vision/ | Ball and goal detection (plain Python + OpenCV) | P7, P8 |
| kinematics/ | FK / IK (plain Python + tests) | P5 |
| ros2_ws/ | ROS 2 packages (glue, state machine, URDF, launch) | P9, P10 |
| firmware/esp32/ | ESP32 servo code | P4, P3 |
| matlab/ | MATLAB / Simulink (bonus) | P6 |
| simulation/ | Gazebo (bonus) | P11 |
| dashboard/ | Web dashboard (bonus) | P12 |
| cad/ | 3D models | P1, P2 |
| electronics/ | Wiring and BoM | P3 |
| docs/ | Report parts, results, figures, slides | everyone |

## Rules
1. `main` always works. `dev` is for integration. Work on `feature/<area>-<what>` branches.
2. Open a Pull Request into `dev`, get one review, merge within 1 to 3 days.
3. Pull `dev` every day before you start.
4. All numbers (lengths, limits, camera pose) come from
   `ros2_ws/src/kicker_bringup/config/robot_params.yaml`.
5. Topic names and types are in `docs/topics.md`.
6. Big files (videos, raw datasets) go on Drive. Put the link here.

## Setup (vision / kinematics, no ROS needed)

## Links
- Drive (videos, datasets): TODO
- Shared report: TODO
