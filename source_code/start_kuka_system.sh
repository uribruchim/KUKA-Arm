#!/bin/bash

set -e

source /opt/ros/humble/setup.bash
source "$HOME/kuka_model_ws/install/setup.bash"

echo
echo "=========================================="
echo "KUKA SYSTEM STARTUP"
echo "=========================================="
echo

echo "[1/3] Starting MoveIt..."

ros2 launch kuka_kr_moveit_config \
    moveit_planning_fake_hardware.launch.py \
    robot_model:=kr6_r900_2 \
    robot_family:=agilus &

MOVEIT_PID=$!

echo
echo "[2/3] Waiting for MoveIt planning scene..."

until ros2 service list 2>/dev/null | grep -q '^/apply_planning_scene$'
do
    sleep 1
done

echo "MoveIt ready."
sleep 2

echo
echo "[3/3] Loading permanent safety environment..."

python3 "$HOME/safety_environment.py"

echo
echo "Verifying geometry + numerical safety configuration..."
python3 "$HOME/safety_check.py"

echo
echo "=========================================="
echo "SYSTEM READY"
echo "Collision environment and safety limits verified."
echo "=========================================="
echo
echo "RViz-only surface click-to-move:"
echo "  python3 ~/click_to_move.py"
echo
echo "Physical-enabled surface click-to-move:"
echo "  python3 ~/click_to_move.py --execute"
echo "  (Every move still requires RViz preview + explicit E approval.)"
echo

wait $MOVEIT_PID
