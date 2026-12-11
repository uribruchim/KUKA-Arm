# VLM-Guided Robotic Bin Picking

Uri Bruchim's B.Sc. Mechanical Engineering final project at Ben-Gurion University of the Negev, supervised by Prof. Amir Shapiro.

The system retrieves a target object from a cluttered bin using a KUKA KR6 R900-2, an Intel RealSense D415 RGB-D camera, and a vacuum end effector. Grounding DINO and SAM 2.1 generate candidate masks, and Qwen3-VL selects the object from an English description. Masked depth samples form a point cloud used to estimate the contact point and surface normal. ROS 2 and MoveIt 2 plan and preview the motion in RViz. The host reads joint state through OpenShowVar and sends approved motion through EthernetKRL.

[Project website, results, and demo videos](https://uribruchim.github.io/KUKA-Arm/)

## Source

The [source release](source_code/) comes from the December 7, 2026 lab backups.

| Files | Purpose |
| --- | --- |
| [kuka_vlm_app/](source_code/kuka_vlm_app/) and [vlm_ui_backend.py](source_code/vlm_ui_backend.py) | Local Gradio launcher, operator workflow, and execution approval |
| [vlm_orchestrator.py](source_code/vlm_orchestrator.py), [vlm_artifacts/](source_code/vlm_artifacts/), and [surface_target.py](source_code/surface_target.py) | RGB-D capture, semantic selection, segmentation, and grasp geometry |
| [robot_motion.py](source_code/robot_motion.py), [axial_contact.py](source_code/axial_contact.py), and [safety_environment.py](source_code/safety_environment.py) | Motion planning, contact and retract, and collision scene |
| [vlm_execute_frozen_plan.py](source_code/vlm_execute_frozen_plan.py) and [kuka_client.py](source_code/kuka_client.py) | Approved trajectory execution and host-side KUKA communication |
| [MoveIt and robot description files](source_code/kuka_model_ws/src/kuka_robot_descriptions/) | Lab URDF, vacuum tool, SRDF, planning parameters, joint limits, and launch templates |

## Reproducing the software setup

1. Use Ubuntu 22.04 with ROS 2 Humble, MoveIt 2, ros2_control, RViz 2, and colcon. The code expects the contents of `source_code/` under `/home/lab` and the ROS workspace at `/home/lab/kuka_model_ws`. Adapt application paths if you use a different layout.
2. Clone [kroshu/kuka_robot_descriptions](https://github.com/kroshu/kuka_robot_descriptions/tree/3a2b8b57e3f8a07847b136ecb168b82d837b5c37) at commit `3a2b8b57e3f8a07847b136ecb168b82d837b5c37` into `kuka_model_ws/src/kuka_robot_descriptions`. Copy the released overlay into that checkout, preserving the package paths. Resolve ROS dependencies with rosdep and build the workspace with colcon. The overlay uses upstream package manifests and robot meshes.
3. The system Python runs ROS and geometry and needs NumPy, OpenCV, PyYAML, pyrealsense2, psutil, and py-openshowvar. The perception and UI environment at `/home/lab/kuka_vlm_env` used PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.8, Transformers 4.57.1, Gradio 5.49.1, Accelerate 1.11.0, Pillow 11.3.0, and Ultralytics 8.3.220.
4. Provide local Transformers model directories named `Qwen3-VL-4B-Instruct`, `grounding-dino-tiny`, and `sam2.1-hiera-small` in `/home/lab/vlm_artifacts/models/`. The optional YOLO-World proposals use `/home/lab/yolov8l-worldv2.pt` when present. Model weights and recorded RGB-D scenes are external inputs. For new camera captures, configure your own D415 serial in place of `000000000000`.
5. Start the fake-hardware stack from the lab-layout account. In a second terminal, start the managed UI in explicit `demo` mode. It opens at `127.0.0.1:7860`. Use a local RGB-D capture and **Plan in RViz** to inspect the trajectory.

   ~~~bash
   ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 /home/lab/start_kuka_system.sh
   ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 /home/lab/kuka_vlm_app/kuka-vlm-launch demo
   ~~~

The public copy uses a documentation IP (`192.0.2.1`) in place of the lab controller address. The default contact profile enables preview and disables physical contact. The 3 mm profile records the demo setup and is specific to that cell. Physical execution requires the installed KRC services and controller configuration, along with cell-specific camera and tool calibration. The backups contained partial controller transcriptions. A verified controller export is required to reproduce the KRC setup.

The ROS overlay includes files from the pinned upstream repository under its [Apache 2.0 license](source_code/kuka_model_ws/src/kuka_robot_descriptions/LICENSE). The project modified the robot and robot macro Xacros, the arm SRDF macro, and the OMPL planning configuration, and added the vacuum tool Xacro.
