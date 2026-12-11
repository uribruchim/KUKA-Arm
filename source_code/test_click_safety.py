"""Offline regression checks; all ROS calls and robot interfaces are mocked."""
import contextlib
import io
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import click_to_move as click
import kuka_client
import robot_motion


def surface():
    return NS(
        approach_point_base=[-0.5, -0.35, 0.04],
        surface_point_base=[-0.5, -0.35, 0.02], normal_base=[0, 0, 1],
        pixel_u=1, pixel_v=1, plane_rms_m=0.001, inlier_count=10,
        raw_count=10, inlier_ratio=1, planarity_ratio=0.01,
        temporal_valid_frames=12, temporal_total_frames=12,
        normal_median_deviation_deg=0, normal_p90_deviation_deg=0,
    )


class ClickSafetyTests(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.pole_limit = patch.object(click, "pick_pole_tcp_limit", return_value=0.158)
        self.pole_limit.start()
        self.addCleanup(self.pole_limit.stop)

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def test_collinear_reduction_preserves_ordered_joint_path(self):
        start = [0.0] * 6
        points = [
            [1.0] * 6,
            [2.0] * 6,
            [3.0] * 6,
        ]

        reduced = robot_motion.remove_collinear_waypoints(start, points)

        self.assertEqual(reduced, [[3.0] * 6])

    def test_collinear_reduction_keeps_a_real_corner(self):
        start = [0.0] * 6
        corner = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        final = [2.0, 1.0, 0.0, 0.0, 0.0, 0.0]

        reduced = robot_motion.remove_collinear_waypoints(
            start,
            [corner, final],
        )

        self.assertEqual(reduced, [corner, final])

    def test_collinear_reduction_keeps_final_and_rejects_empty_path(self):
        final = [0.0] * 6
        self.assertEqual(
            robot_motion.remove_collinear_waypoints([0.0] * 6, [final]),
            [final],
        )
        with self.assertRaisesRegex(ValueError, "empty trajectory"):
            robot_motion.remove_collinear_waypoints([0.0] * 6, [])

    def test_openshowvar_reconnects_once_after_broken_pipe(self):
        stale = Mock()
        stale.read.side_effect = BrokenPipeError(32, "Broken pipe")
        fresh = Mock()
        fresh.read.return_value = b"A1 1 A2 2 A3 3 A4 4 A5 5 A6 6"

        with patch.object(kuka_client, "openshowvar", side_effect=[stale, fresh]) as open_reader:
            reader = click.RealKukaState()
            joints = reader.get_joints()

        self.assertEqual(joints, [1, 2, 3, 4, 5, 6])
        stale.close.assert_called_once()
        self.assertEqual(open_reader.call_count, 2)
        fresh.read.assert_called_once_with("$AXIS_ACT", False)

    def test_openshowvar_reconnects_after_empty_response(self):
        stale = Mock()

        def empty_socket_response(*_args):
            stale.rsp = b""
            raise kuka_client.struct.error("empty response")

        stale.read.side_effect = empty_socket_response
        fresh = Mock()
        fresh.read.return_value = "A1 6 A2 5 A3 4 A4 3 A5 2 A6 1"

        with patch.object(kuka_client, "openshowvar", side_effect=[stale, fresh]) as open_reader:
            reader = click.RealKukaState()
            joints = reader.get_joints()

        self.assertEqual(joints, [6, 5, 4, 3, 2, 1])
        stale.close.assert_called_once()
        self.assertEqual(open_reader.call_count, 2)

    def test_openshowvar_fails_closed_after_one_unsuccessful_reconnect(self):
        stale = Mock()
        stale.read.side_effect = BrokenPipeError(32, "Broken pipe")
        replacement = Mock()
        replacement.read.side_effect = BrokenPipeError(32, "Broken pipe")

        with patch.object(kuka_client, "openshowvar", side_effect=[stale, replacement]) as open_reader:
            reader = click.RealKukaState()
            with self.assertRaisesRegex(RuntimeError, "after one reconnection"):
                reader.get_joints()

        self.assertEqual(open_reader.call_count, 2)
        stale.close.assert_called_once()

    def test_execution_state_reconnect_preserves_motion_socket(self):
        stale = Mock()
        stale.read.side_effect = BrokenPipeError(32, "Broken pipe")
        fresh = Mock()
        fresh.read.return_value = b"A1 1 A2 2 A3 3 A4 4 A5 5 A6 6"
        motion_socket = Mock()

        client = kuka_client.KukaClient()
        client.robot = stale
        client.sock = motion_socket

        with patch.object(
            kuka_client,
            "_open_state_connection",
            return_value=fresh,
        ) as reopen:
            joints = client.get_joints()

        self.assertEqual(joints, [1, 2, 3, 4, 5, 6])
        stale.close.assert_called_once()
        reopen.assert_called_once_with(client.cfg)
        self.assertIs(client.sock, motion_socket)
        motion_socket.close.assert_not_called()

    def test_execution_state_reconnect_fails_closed_after_one_retry(self):
        stale = Mock()
        stale.read.side_effect = BrokenPipeError(32, "Broken pipe")
        replacement = Mock()
        replacement.read.side_effect = TimeoutError("state read timed out")
        motion_socket = Mock()

        client = kuka_client.KukaClient()
        client.robot = stale
        client.sock = motion_socket

        with patch.object(
            kuka_client,
            "_open_state_connection",
            return_value=replacement,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "after one execution-time reconnection",
            ):
                client.get_joints()

        self.assertIs(client.sock, motion_socket)
        motion_socket.close.assert_not_called()

    def test_bad_start_rejected_before_fk_or_planning(self):
        away = list(click.HOME_JOINTS_DEG)
        away[0] += 1
        for state in (away, [0] * 5, [math.nan] * 6, [999] * 6):
            with self.subTest(state=state):
                bridge = Mock()
                with self.assertRaises((ValueError, RuntimeError)):
                    click.plan_surface_target(
                        Mock(get_joints=Mock(return_value=state)), bridge,
                        click.KukaConfig(), surface(), "test",
                    )
                bridge.compute_fk.assert_not_called()
                bridge.plan_to_pose.assert_not_called()

    def test_fk_failure_retries_and_return_ends_at_measured_start(self):
        start = list(click.HOME_JOINTS_DEG)
        start[0] += 0.1
        end = list(start)
        end[0] += 0.4
        end_after_fk_retry = list(start)
        end_after_fk_retry[0] += 0.5
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock(compute_fk=Mock(return_value=pose))
        with (
            patch.object(click, "make_orientation_candidates", return_value=([("test", [0, 0, 0, 1])], 0)),
            patch.object(
                click,
                "compute_collision_aware_transit_plan",
                side_effect=[
                    (None, [click.deg_to_rad(end)]),
                    (None, [click.deg_to_rad(end_after_fk_retry)]),
                    (None, [click.deg_to_rad(end_after_fk_retry)]),
                ],
            ) as planner,
            patch.object(
                click,
                "validate_planned_waypoints",
                side_effect=[[end], [end_after_fk_retry], [end_after_fk_retry]],
            ),
            patch.object(
                click,
                "densify_and_validate_collision_free",
                side_effect=[[end], [end_after_fk_retry]],
            ),
            patch.object(click, "_validate_final_pose_against_surface", side_effect=[RuntimeError("bad final FK"), (0, 0)]) as fk,
        ):
            plan = click.plan_surface_target(
                Mock(get_joints=Mock(return_value=start)), bridge,
                click.KukaConfig(), surface(), "test",
            )
        self.assertEqual(planner.call_count, 3)
        self.assertEqual(fk.call_count, 2)
        self.assertEqual(
            plan.waypoints_deg,
            [start, end_after_fk_retry, end_after_fk_retry, start],
        )
        self.assertEqual(plan.waypoints_rad[-1], click.deg_to_rad(start))

    def test_duplicate_moveit_path_is_skipped_until_a_unique_path_arrives(self):
        start = list(click.HOME_JOINTS_DEG)
        first = list(start)
        first[0] += 0.2
        second = list(start)
        second[0] += 0.3
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock(compute_fk=Mock(return_value=pose))
        with (
            patch.object(click, "make_orientation_candidates", return_value=([("test", [0, 0, 0, 1])], 0)),
            patch.object(
                click,
                "compute_collision_aware_transit_plan",
                side_effect=[
                    (None, [click.deg_to_rad(first)]),
                    (None, [click.deg_to_rad(first)]),
                    (None, [click.deg_to_rad(second)]),
                    (None, [click.deg_to_rad(second)]),
                ],
            ) as planner,
            patch.object(
                click,
                "validate_planned_waypoints",
                side_effect=[[first], [first], [second], [second]],
            ),
            patch.object(
                click,
                "densify_and_validate_collision_free",
                side_effect=[RuntimeError("collision"), [second]],
            ) as dense,
            patch.object(click, "_validate_final_pose_against_surface", return_value=(0, 0)),
        ):
            result = click.plan_surface_target(
                Mock(get_joints=Mock(return_value=start)), bridge,
                click.KukaConfig(), surface(), "test",
            )
        self.assertEqual(planner.call_count, 4)
        self.assertEqual(dense.call_count, 2)
        self.assertEqual(result.waypoints_deg[1], second)

    def test_dense_validation_samples_are_not_physical_commands(self):
        start = list(click.HOME_JOINTS_DEG)
        endpoint = list(start)
        endpoint[0] += 2.0
        validation_only = list(start)
        validation_only[0] += 0.5
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock(compute_fk=Mock(return_value=pose))

        with (
            patch.object(
                click,
                "make_orientation_candidates",
                return_value=([("test", [0, 0, 0, 1])], 0),
            ),
            patch.object(
                click,
                "compute_collision_aware_transit_plan",
                side_effect=[
                    (None, [click.deg_to_rad(endpoint)]),
                    RuntimeError("no optional route"),
                ],
            ),
            patch.object(
                click,
                "validate_planned_waypoints",
                return_value=[endpoint],
            ),
            patch.object(
                click,
                "densify_and_validate_collision_free",
                return_value=[validation_only, endpoint],
            ) as dense,
            patch.object(
                click,
                "_validate_final_pose_against_surface",
                return_value=(0, 0),
            ),
        ):
            plan = click.plan_surface_target(
                Mock(get_joints=Mock(return_value=start)),
                bridge,
                click.KukaConfig(),
                surface(),
                "test",
            )

        dense.assert_called_once()
        self.assertEqual(plan.waypoints_deg, [start, endpoint, endpoint, start])
        self.assertNotIn(validation_only, plan.waypoints_deg)

    def test_optional_route_search_selects_shorter_safe_candidate(self):
        start = list(click.HOME_JOINTS_DEG)
        longer = list(start)
        longer[0] += 5.0
        shorter = list(start)
        shorter[0] += 2.0
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock(compute_fk=Mock(return_value=pose))
        with (
            patch.object(click, "make_orientation_candidates", return_value=([("test", [0, 0, 0, 1])], 0)),
            patch.object(
                click,
                "compute_collision_aware_transit_plan",
                side_effect=[
                    (None, [click.deg_to_rad(longer)]),
                    (None, [click.deg_to_rad(shorter)]),
                ],
            ) as planner,
            patch.object(
                click,
                "validate_planned_waypoints",
                side_effect=[[longer], [shorter]],
            ),
            patch.object(
                click,
                "densify_and_validate_collision_free",
                side_effect=[[longer], [shorter]],
            ) as dense,
            patch.object(click, "_trajectory_score", side_effect=[20.0, 10.0]),
            patch.object(click, "_validate_final_pose_against_surface", return_value=(0, 0)),
        ):
            result = click.plan_surface_target(
                Mock(get_joints=Mock(return_value=start)), bridge,
                click.KukaConfig(), surface(), "test",
            )

        self.assertEqual(planner.call_count, 2)
        self.assertEqual(dense.call_count, 2)
        self.assertEqual(result.waypoints_deg[1], shorter)

    def test_positive_a1_prefix_is_tried_and_checked_with_the_full_outbound_path(self):
        home = list(click.HOME_JOINTS_DEG)
        detour = [[home[0] + 6.0, *home[1:]], [home[0] + 2.0, *home[1:]]]
        positive = [home[0] + 8.0, *home[1:]]
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock(compute_fk=Mock(return_value=pose))
        with (
            patch.object(click, "make_orientation_candidates", return_value=([("test", [0, 0, 0, 1])], 0)),
            patch.object(
                click, "compute_collision_aware_transit_plan",
                side_effect=[(None, [click.deg_to_rad(point) for point in detour]),
                             (None, [click.deg_to_rad(positive)])],
            ) as planner,
            patch.object(click, "densify_and_validate_collision_free", return_value=[]) as dense,
            patch.object(click, "_validate_final_pose_against_surface", return_value=(0, 0)),
        ):
            result = click.plan_surface_target(
                Mock(get_joints=Mock(return_value=home)), bridge,
                click.KukaConfig(), surface(), "test",
            )

        self.assertAlmostEqual(
            planner.call_args.args[1][0], math.radians(home[0] + click.A1_PREFERRED_START_DEG),
        )
        self.assertEqual(dense.call_args.args[1], home)
        self.assertAlmostEqual(result.waypoints_deg[1][0], positive[0])
        self.assertEqual(result.waypoints_deg[-1], home)

    def test_pick_planner_sends_a_hard_a1_path_constraint(self):
        start = click.deg_to_rad(click.HOME_JOINTS_DEG)
        target = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock()
        bridge._call.return_value = NS(motion_plan_response=NS(
            error_code=NS(val=click.MoveItErrorCodes.SUCCESS),
            trajectory=NS(joint_trajectory=NS(
                joint_names=robot_motion.JOINT_NAMES,
                points=[NS(positions=start)],
            )),
        ))
        robot_motion.MoveItBridge.plan_to_pose(bridge, start, target, a1_min_rad=start[0])
        request = bridge._call.call_args.args[1].motion_plan_request
        constraint, = request.path_constraints.joint_constraints
        self.assertEqual(constraint.joint_name, "joint_1")
        self.assertAlmostEqual(constraint.position - constraint.tolerance_below, start[0])

    def test_pick_guards_reject_left_waypoints_and_pole_clearance(self):
        home = list(click.HOME_JOINTS_DEG)
        with self.assertRaisesRegex(ValueError, "crosses left of HOME"):
            click.validate_pick_a1(home[0], [home, [home[0] - 0.1, *home[1:]], home])
        start = click._make_target_pose([0.15, 0, 0], [0, 0, 0, 1])
        too_close = click._make_target_pose([0.16, 0, 0], [0, 0, 0, 1])
        click.validate_pick_tcp_x(start, 0.158)
        with self.assertRaisesRegex(RuntimeError, "too close to the pole"):
            click.validate_pick_tcp_x(too_close, 0.158)

    def test_recovery_tries_the_direct_exact_home_route_first(self):
        home = list(click.HOME_JOINTS_DEG)
        current = [home[0] - 2.0, *home[1:]]
        bridge = Mock()
        with patch.object(click, "densify_and_validate_collision_free") as dense:
            recovery = click.plan_recovery_to_home(
                Mock(get_joints=Mock(return_value=current)), bridge, click.KukaConfig(),
            )

        bridge.plan.assert_not_called()
        dense.assert_called_once_with(bridge, current, [home], max_joint_step_deg=0.5)
        self.assertEqual(recovery.waypoints_deg, [home])

    def test_recovery_uses_the_shorter_of_two_validated_detours(self):
        home = list(click.HOME_JOINTS_DEG)
        current = [home[0] - 2.0, *home[1:]]
        farther = [home[0] - 8.0, home[1] + 4.0, *home[2:]]
        closer = [home[0] - 4.0, home[1] + 1.0, *home[2:]]
        bridge = Mock(plan=Mock(side_effect=[
            (None, [click.deg_to_rad(farther)]),
            (None, [click.deg_to_rad(closer)]),
        ]))
        with patch.object(
            click, "densify_and_validate_collision_free",
            side_effect=[RuntimeError("direct route blocked"), [], [], RuntimeError("shortcut blocked")],
        ) as dense:
            recovery = click.plan_recovery_to_home(
                Mock(get_joints=Mock(return_value=current)), bridge, click.KukaConfig(),
            )

        self.assertEqual(dense.call_count, 4)
        self.assertAlmostEqual(recovery.waypoints_deg[0][0], closer[0])
        self.assertEqual(recovery.waypoints_deg[-1], home)

    def test_recovery_shortcut_is_retained_only_after_dense_validation(self):
        start = [0.0] * 6
        corner = [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        end = [0.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        bridge = Mock()
        for collision in (False, True):
            with self.subTest(collision=collision), patch.object(
                click, "densify_and_validate_collision_free",
                side_effect=RuntimeError("blocked") if collision else None,
            ) as dense:
                result = click.shorten_validated_recovery_route(bridge, start, [corner, end])
                dense.assert_called_once_with(bridge, start, [end], max_joint_step_deg=0.5)
                self.assertEqual(result, [corner, end] if collision else [end])

    def test_optional_route_failure_keeps_first_safe_fallback(self):
        start = list(click.HOME_JOINTS_DEG)
        first = list(start)
        first[0] += 1.0
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])
        bridge = Mock(compute_fk=Mock(return_value=pose))
        with (
            patch.object(click, "make_orientation_candidates", return_value=([("test", [0, 0, 0, 1])], 0)),
            patch.object(
                click,
                "compute_collision_aware_transit_plan",
                side_effect=[
                    (None, [click.deg_to_rad(first)]),
                    RuntimeError("optional alternate timed out"),
                ],
            ) as planner,
            patch.object(click, "validate_planned_waypoints", return_value=[first]),
            patch.object(click, "densify_and_validate_collision_free", return_value=[first]),
            patch.object(click, "_trajectory_score", return_value=5.0),
            patch.object(click, "_validate_final_pose_against_surface", return_value=(0, 0)),
        ):
            result = click.plan_surface_target(
                Mock(get_joints=Mock(return_value=start)), bridge,
                click.KukaConfig(), surface(), "test",
            )

        self.assertEqual(planner.call_count, 2)
        self.assertEqual(result.waypoints_deg[1], first)

    def test_only_timeout_or_dense_collision_evidence_earns_more_search(self):
        generic_failure = RuntimeError("MoveIt returned FAILURE")
        generic_failure.result = NS(error_code=NS(val=99999))
        timed_out = RuntimeError("MoveIt timed out")
        timed_out.result = NS(error_code=NS(val=click.MoveItErrorCodes.TIMED_OUT))

        self.assertFalse(click._is_worth_extended_search(generic_failure, True))
        self.assertFalse(click._is_worth_extended_search(TimeoutError("service"), False))
        self.assertTrue(click._is_worth_extended_search(TimeoutError("service"), True))
        self.assertTrue(click._is_worth_extended_search(timed_out, True))
        self.assertTrue(
            click._is_worth_extended_search(
                RuntimeError("Dense collision validation failed at segment 1"),
                False,
            )
        )

    def test_no_route_search_extends_only_for_explicit_planner_timeout(self):
        start = list(click.HOME_JOINTS_DEG)
        pose = click._make_target_pose([0, 0, 0], [0, 0, 0, 1])

        for code, expected_attempts in (
            (99999, click.MAX_PATH_ATTEMPTS),
            (click.MoveItErrorCodes.TIMED_OUT,
             click.MAX_PATH_ATTEMPTS + click.MAX_TIMEOUT_EXTRA_ATTEMPTS),
        ):
            with self.subTest(code=code):
                bridge = Mock(compute_fk=Mock(return_value=pose))

                def fail_plan(*_args, **_kwargs):
                    error = RuntimeError("simulated MoveIt planning failure")
                    error.result = NS(error_code=NS(val=code))
                    raise error

                with (
                    patch.object(click, "make_orientation_candidates", return_value=([("test", [0, 0, 0, 1])], 0)),
                    patch.object(click, "is_target_safe", return_value=True),
                    patch.object(click, "compute_collision_aware_transit_plan", side_effect=fail_plan) as planner,
                    patch.object(click.time, "monotonic", return_value=0),
                    self.assertRaises(RuntimeError),
                ):
                    click.plan_surface_target(
                        Mock(get_joints=Mock(return_value=start)), bridge,
                        click.KukaConfig(), surface(), "test",
                    )

                self.assertEqual(planner.call_count, expected_attempts)

    def test_pose_request_uses_bounded_retry_time_argument(self):
        bridge = object.__new__(click.MoveItBridge)
        bridge.plan_client = Mock()
        response = NS(
            motion_plan_response=NS(
                error_code=NS(val=1),
                trajectory=NS(
                    joint_trajectory=NS(
                        joint_names=list(click.JOINT_NAMES),
                        points=[NS(positions=[0.0] * 6)],
                    )
                ),
            )
        )
        with patch.object(click.MoveItBridge, "_call", return_value=response) as call:
            bridge.plan_to_pose(
                [0.0] * 6,
                click._make_target_pose([0, 0, 0], [0, 0, 0, 1]),
                allowed_planning_time_s=3.25,
            )
        request = call.call_args.args[1]
        self.assertEqual(request.motion_plan_request.allowed_planning_time, 3.25)

    def test_camera_recreates_aligner_after_first_processing_block_error(self):
        camera = click.RealSenseCamera.__new__(click.RealSenseCamera)
        frame = Mock()
        frame.get_depth_frame.return_value = Mock()
        frame.get_color_frame.return_value = Mock()
        camera.pipeline = Mock()
        camera.pipeline.wait_for_frames.return_value = frame
        camera.align = Mock()
        camera.align.process.side_effect = RuntimeError("processing block")
        camera.consecutive_align_errors = 0
        camera.consecutive_incomplete_framesets = 0
        fresh_aligner = Mock()
        aligned = Mock()
        fresh_aligner.process.return_value = aligned
        with patch.object(click.rs, "align", return_value=fresh_aligner):
            self.assertIsNone(camera.next_aligned_frames())
            self.assertIs(camera.next_aligned_frames(), aligned)
        self.assertEqual(camera.consecutive_align_errors, 0)

    def test_camera_restarts_pipeline_once_after_repeated_alignment_error(self):
        camera = click.RealSenseCamera.__new__(click.RealSenseCamera)
        frame = Mock()
        frame.get_depth_frame.return_value = Mock()
        frame.get_color_frame.return_value = Mock()
        camera.pipeline = Mock()
        camera.pipeline.wait_for_frames.return_value = frame
        camera.align = Mock()
        camera.align.process.side_effect = RuntimeError("processing block 1")
        camera.consecutive_align_errors = 0
        camera.consecutive_incomplete_framesets = 0
        camera.pipeline_restart_used = False
        reset_aligner = Mock()
        reset_aligner.process.side_effect = RuntimeError("processing block 2")
        after_restart = Mock()
        after_restart.process.side_effect = RuntimeError("processing block 3")

        def restart_stream():
            camera.align = after_restart
            camera.intrinsics = "refreshed"

        with (
            patch.object(click.rs, "align", return_value=reset_aligner),
            patch.object(camera, "_start_pipeline", side_effect=restart_stream) as restart,
        ):
            self.assertIsNone(camera.next_aligned_frames())
            self.assertIsNone(camera.next_aligned_frames())
            with self.assertRaisesRegex(
                click.RealSenseCaptureError,
                "one pipeline restart",
            ):
                camera.next_aligned_frames()
        camera.pipeline.stop.assert_called_once()
        restart.assert_called_once()

    def test_preview_requires_successful_action_and_controller_result(self):
        for status, code, accepted, done, ok in (
            (4, 0, True, True, True),
            (6, 0, True, True, False),
            (5, 0, True, True, False),
            (4, -1, True, True, False),
            (4, 0, False, True, False),
            (4, 0, True, False, False),
        ):
            with self.subTest(status=status, code=code, accepted=accepted, done=done):
                result_future = Mock()
                result_future.done.return_value = done
                result_future.result.return_value = NS(status=status, result=NS(error_code=code))
                handle = Mock(accepted=accepted)
                handle.get_result_async.return_value = result_future
                goal_future = Mock()
                goal_future.done.return_value = True
                goal_future.result.return_value = handle
                client = Mock()
                client.wait_for_server.return_value = True
                client.send_goal_async.return_value = goal_future
                with patch.object(click, "ActionClient", return_value=client), patch.object(click.rclpy, "spin_until_future_complete"):
                    if ok:
                        click.send_to_fake_controller(Mock(), [[0.0] * 6], 0.01)
                    else:
                        with self.assertRaises(RuntimeError):
                            click.send_to_fake_controller(Mock(), [[0.0] * 6], 0.01)

    def test_preview_command_wait_pumps_camera_events(self):
        fake_stdin = Mock()
        fake_stdin.isatty.return_value = True
        fake_stdin.readline.return_value = "c\n"

        with (
            patch.object(click.sys, "stdin", fake_stdin),
            patch.object(
                click.select,
                "select",
                side_effect=[([], [], []), ([fake_stdin], [], [])],
            ),
            patch.object(click.cv2, "waitKey", return_value=-1) as wait_key,
        ):
            command = click._read_command_with_gui_events("Command: ")

        self.assertEqual(command, "c\n")
        self.assertEqual(wait_key.call_count, 2)
        fake_stdin.readline.assert_called_once_with()

    def test_sparse_rviz_preview_has_minimum_inspection_duration(self):
        sparse_count = 4
        seconds_per_point = click._rviz_seconds_per_point(sparse_count)
        self.assertGreaterEqual(
            seconds_per_point * sparse_count,
            click.RVIZ_MIN_PREVIEW_DURATION_S,
        )
        dense_count = 4000
        self.assertEqual(
            click._rviz_seconds_per_point(dense_count),
            click.RVIZ_SECONDS_PER_POINT,
        )

    def test_rviz_only_preview_returns_without_terminal_prompt(self):
        home = list(click.HOME_JOINTS_DEG)
        plan = NS(
            current_rad=click.deg_to_rad(home),
            waypoints_rad=[click.deg_to_rad(home)],
        )
        with (
            patch.object(click, "send_to_fake_controller") as send,
            patch.object(click, "sync_rviz_to_real_state"),
            patch.object(click, "_read_command_with_gui_events") as read_command,
        ):
            click.preview_and_maybe_execute(plan, Mock(), None, Mock(), False)
        send.assert_called_once()
        read_command.assert_not_called()

    def test_realsense_alignment_error_reports_exact_stage(self):
        camera = Mock(intrinsics=Mock())
        camera.next_aligned_frames.side_effect = click.RealSenseCaptureError(
            "RealSense align.process failed: processing block failed"
        )
        with self.assertRaisesRegex(RuntimeError, "RealSense align.process failed"):
            click.process_pixel_target(
                click.PixelTarget(100, 100), camera, Mock(), None, Mock(),
                click.KukaConfig(), False,
            )

    def test_camera_drops_incomplete_frameset_without_calling_align(self):
        camera = click.RealSenseCamera.__new__(click.RealSenseCamera)
        camera.pipeline = Mock()
        camera.pipeline.wait_for_frames.return_value = NS(
            get_depth_frame=Mock(return_value=None),
            get_color_frame=Mock(return_value=Mock()),
        )
        camera.align = Mock()
        camera.consecutive_align_errors = 0
        camera.consecutive_incomplete_framesets = 0
        with patch.object(click, "MAX_INCOMPLETE_FRAMESETS", 2):
            self.assertIsNone(camera.next_aligned_frames())
        camera.align.process.assert_not_called()

    def test_postexecution_returns_cleanly_and_syncs_measured_home(self):
        home = list(click.HOME_JOINTS_DEG)
        plan = NS(current_deg=home, current_rad=click.deg_to_rad(home),
                  waypoints_deg=[home], waypoints_rad=[click.deg_to_rad(home)])
        # These mocks never connect to any socket or create a ROS action.
        motion = Mock()
        motion.connected = True
        with (
            patch.object(click, "send_to_fake_controller"),
            patch.object(click, "sync_rviz_to_real_state") as sync,
            patch.object(click, "execute_waypoints", return_value=home) as execute,
            patch("builtins.input", return_value="e"),
        ):
            click.preview_and_maybe_execute(
                plan, Mock(get_joints=Mock(return_value=home)), motion, Mock(), True,
            )
        execute.assert_called_once()
        motion.close.assert_not_called()
        motion.connect.assert_not_called()
        self.assertEqual(sync.call_count, 2)
        self.assertEqual(sync.call_args.args[1], click.deg_to_rad(home))

    def test_execution_fails_closed_if_persistent_motion_session_is_lost(self):
        home = list(click.HOME_JOINTS_DEG)
        plan = NS(current_deg=home, current_rad=click.deg_to_rad(home),
                  waypoints_deg=[home], waypoints_rad=[click.deg_to_rad(home)])
        motion = Mock()
        motion.connected = False

        with (
            patch.object(click, "send_to_fake_controller"),
            patch.object(click, "sync_rviz_to_real_state"),
            patch("builtins.input", return_value="e"),
            self.assertRaisesRegex(RuntimeError, "restart PCMOVELIVE"),
        ):
            click.preview_and_maybe_execute(
                plan, Mock(get_joints=Mock(return_value=home)), motion, Mock(), True,
            )

        motion.connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
