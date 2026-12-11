#!/usr/bin/env python3

import argparse
import math
import re
import socket
import struct
import sys
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from py_openshowvar import openshowvar


@dataclass(frozen=True)
class KukaConfig:
    robot_ip: str = "192.0.2.1"
    eki_port: int = 54600
    varproxy_port: int = 7000

    socket_timeout_s: float = 5.0
    tcp_keepalive_idle_s: int = 30
    tcp_keepalive_interval_s: int = 10
    tcp_keepalive_count: int = 3
    poll_interval_s: float = 0.10
    motion_timeout_s: float = 180.0
    joint_tolerance_deg: float = 0.20
    stable_samples: int = 5
    min_command_delta_deg: float = 0.05
    max_single_command_delta_deg: float = 360.0

    # Intentionally unset until verified software limits are entered.
    # Expected format:
    # (
    #     (A1_min, A1_max),
    #     (A2_min, A2_max),
    #     (A3_min, A3_max),
    #     (A4_min, A4_max),
    #     (A5_min, A5_max),
    #     (A6_min, A6_max),
    # )
    joint_limits_deg: Optional[Sequence[Sequence[float]]] = None


def _open_state_connection(config: KukaConfig):
    """Open OpenShowVar with a bounded socket operation timeout."""
    robot = openshowvar(config.robot_ip, config.varproxy_port)
    robot.sock.settimeout(config.socket_timeout_s)
    return robot


def _enable_tcp_keepalive(sock: socket.socket, config: KukaConfig) -> None:
    """Keep the one controller-owned EKI session alive for the app lifetime."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

    platform_options = (
        ("TCP_KEEPIDLE", config.tcp_keepalive_idle_s),
        ("TCP_KEEPINTVL", config.tcp_keepalive_interval_s),
        ("TCP_KEEPCNT", config.tcp_keepalive_count),
    )
    for option_name, value in platform_options:
        option = getattr(socket, option_name, None)
        if option is not None:
            sock.setsockopt(socket.IPPROTO_TCP, option, int(value))


class KukaStateReader:
    """Read-only OpenShowVar access to the KUKA's measured joint state."""

    AXIS_RE = {
        i: re.compile(
            rf"\bA{i}\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)"
        )
        for i in range(1, 7)
    }

    def __init__(self, config: KukaConfig = KukaConfig()):
        self.cfg = config
        self.robot = self._open_connection()

    def _open_connection(self):
        return _open_state_connection(self.cfg)

    def _reconnect(self):
        old_robot = self.robot
        self.robot = None
        if old_robot is not None:
            try:
                old_robot.close()
            except Exception:
                pass
        self.robot = self._open_connection()

    def close(self) -> None:
        if self.robot is not None:
            try:
                self.robot.close()
            finally:
                self.robot = None

    def get_joints(self) -> List[float]:
        if self.robot is None:
            raise RuntimeError("KUKA state reader is closed.")

        raw = None
        for attempt in range(2):
            try:
                raw = self.robot.read("$AXIS_ACT", False)
                if raw is None or raw == b"" or raw == "":
                    raise ConnectionError(
                        "OpenShowVar returned no data; the state connection may be closed."
                    )
                break
            except struct.error as exc:
                # py_openshowvar turns an EOF (recv returned b"") into a
                # struct.error while decoding the empty response.
                if getattr(self.robot, "rsp", None) != b"":
                    raise
                read_error = ConnectionError(
                    "OpenShowVar peer closed the state connection (empty response)."
                )
                read_error.__cause__ = exc
            except OSError as exc:
                read_error = ConnectionError(
                    f"OpenShowVar socket read failed: {exc}"
                )
                read_error.__cause__ = exc
            else:
                read_error = None

            if attempt == 0:
                print(
                    "OpenShowVar state connection failed; reconnecting once "
                    f"before reading fresh $AXIS_ACT ({read_error})."
                )
                try:
                    self._reconnect()
                except Exception as reconnect_error:
                    raise RuntimeError(
                        "Could not reconnect to OpenShowVar for a fresh "
                        f"$AXIS_ACT read: {reconnect_error}"
                    ) from reconnect_error
                continue

            raise RuntimeError(
                "OpenShowVar could not read fresh $AXIS_ACT data after one "
                f"reconnection: {read_error}"
            ) from read_error

        text = raw.decode(errors="replace") if isinstance(raw, bytes) else str(raw)
        values = []
        for axis in range(1, 7):
            match = self.AXIS_RE[axis].search(text)
            if not match:
                raise RuntimeError(
                    f"Could not parse A{axis} from $AXIS_ACT: {text!r}"
                )

            value = float(match.group(1))
            if not math.isfinite(value):
                raise RuntimeError(f"A{axis} contains invalid value: {value}")
            values.append(value)

        return values


class KukaClient:
    AXIS_RE = {
        i: re.compile(rf"\bA{i}\s+(-?\d+(?:\.\d+)?)")
        for i in range(1, 7)
    }

    def __init__(self, config: KukaConfig = KukaConfig()):
        self.cfg = config
        self.robot = None
        self.sock: Optional[socket.socket] = None

    @property
    def connected(self) -> bool:
        return self.robot is not None and self.sock is not None

    def connect(self) -> None:
        if self.connected:
            return

        try:
            self.robot = _open_state_connection(self.cfg)
        except Exception:
            self.robot = None
            raise

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.cfg.socket_timeout_s)
        _enable_tcp_keepalive(s, self.cfg)

        try:
            s.connect((self.cfg.robot_ip, self.cfg.eki_port))
        except Exception:
            try:
                s.close()
            except Exception:
                pass

            if self.robot is not None:
                try:
                    self.robot.close()
                except Exception:
                    pass

            self.robot = None
            raise

        self.sock = s

    def _reconnect_state_connection(self) -> None:
        """Refresh OpenShowVar without disturbing the EKI motion socket."""
        old_robot = self.robot
        self.robot = None
        if old_robot is not None:
            try:
                old_robot.close()
            except Exception:
                pass
        self.robot = _open_state_connection(self.cfg)

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

            try:
                self.sock.close()
            except OSError:
                pass

            self.sock = None

        if self.robot is not None:
            try:
                self.robot.close()
            except Exception:
                pass

            self.robot = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _require_connection(self) -> None:
        if not self.connected:
            raise RuntimeError(
                "Robot is not connected. Call connect() first."
            )

    def get_joints(self) -> List[float]:
        self._require_connection()

        raw = None
        for attempt in range(2):
            try:
                raw = self.robot.read("$AXIS_ACT", False)
                if raw is None or raw == b"" or raw == "":
                    raise ConnectionError(
                        "OpenShowVar returned no state data."
                    )
                break
            except (OSError, struct.error, ConnectionError) as exc:
                if attempt == 0:
                    print(
                        "Execution state read failed; reconnecting "
                        f"OpenShowVar once without closing EthernetKRL ({exc})."
                    )
                    try:
                        self._reconnect_state_connection()
                    except Exception as reconnect_error:
                        raise RuntimeError(
                            "Could not reconnect OpenShowVar during "
                            f"physical execution: {reconnect_error}"
                        ) from reconnect_error
                    continue

                raise RuntimeError(
                    "OpenShowVar could not read fresh $AXIS_ACT data "
                    f"after one execution-time reconnection: {exc}"
                ) from exc

        if isinstance(raw, bytes):
            text = raw.decode(errors="replace")
        else:
            text = str(raw)

        joints: List[float] = []

        for i in range(1, 7):
            match = self.AXIS_RE[i].search(text)

            if not match:
                raise RuntimeError(
                    f"Could not parse A{i} from $AXIS_ACT: {text!r}"
                )

            value = float(match.group(1))

            if not math.isfinite(value):
                raise RuntimeError(
                    f"A{i} contains invalid value: {value}"
                )

            joints.append(value)

        return joints

    @staticmethod
    def _validate_target_shape(
        target: Sequence[float]
    ) -> List[float]:
        if len(target) != 6:
            raise ValueError(
                "Joint target must contain exactly 6 values. "
                f"Received {len(target)}."
            )

        out = [float(x) for x in target]

        for i, value in enumerate(out, start=1):
            if not math.isfinite(value):
                raise ValueError(
                    f"A{i} target is invalid: {value}"
                )

        return out

    def _validate_joint_limits(
        self,
        target: Sequence[float]
    ) -> None:
        limits = self.cfg.joint_limits_deg

        if limits is None:
            return

        if len(limits) != 6:
            raise ValueError(
                "joint_limits_deg must contain exactly six "
                "(min,max) pairs"
            )

        for i, (value, limit) in enumerate(
            zip(target, limits),
            start=1
        ):
            if len(limit) != 2:
                raise ValueError(
                    f"Joint limit A{i} must contain exactly "
                    "(min,max)"
                )

            lo = float(limit[0])
            hi = float(limit[1])

            if lo > hi:
                raise ValueError(
                    f"Invalid software limits for A{i}: "
                    f"{lo} > {hi}"
                )

            if not (lo <= value <= hi):
                raise ValueError(
                    f"A{i} target {value:.3f} deg is outside "
                    f"configured software limits "
                    f"[{lo:.3f}, {hi:.3f}]"
                )

    def _validate_command_delta(
        self,
        current: Sequence[float],
        target: Sequence[float]
    ) -> None:
        max_delta = float(
            self.cfg.max_single_command_delta_deg
        )

        if max_delta <= 0:
            return

        for i, (current_value, target_value) in enumerate(
            zip(current, target),
            start=1
        ):
            delta = abs(target_value - current_value)

            if delta > max_delta + 1e-6:
                raise ValueError(
                    f"A{i} requested change is {delta:.3f} deg. "
                    f"Maximum permitted change per command is "
                    f"{max_delta:.3f} deg."
                )

    @staticmethod
    def _make_packet(
        target: Sequence[float]
    ) -> bytes:
        a = [float(x) for x in target]

        xml = (
            '<RobotCommand><Pos '
            f'A1="{a[0]:.6f}" '
            f'A2="{a[1]:.6f}" '
            f'A3="{a[2]:.6f}" '
            f'A4="{a[3]:.6f}" '
            f'A5="{a[4]:.6f}" '
            f'A6="{a[5]:.6f}"/>'
            '</RobotCommand>\n'
        )

        return xml.encode("ascii")

    def wait_until_reached(
        self,
        target: Sequence[float],
        *,
        timeout_s: Optional[float] = None,
        tolerance_deg: Optional[float] = None,
        stable_samples: Optional[int] = None
    ) -> List[float]:
        self._require_connection()

        target = self._validate_target_shape(target)

        if timeout_s is None:
            timeout_s = self.cfg.motion_timeout_s
        timeout_s = float(timeout_s)

        if tolerance_deg is None:
            tolerance_deg = self.cfg.joint_tolerance_deg
        tolerance_deg = float(tolerance_deg)

        if stable_samples is None:
            stable_samples = self.cfg.stable_samples
        stable_samples = int(stable_samples)

        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

        if tolerance_deg <= 0:
            raise ValueError("tolerance_deg must be > 0")

        if stable_samples < 1:
            raise ValueError("stable_samples must be >= 1")

        deadline = time.monotonic() + timeout_s
        consecutive = 0
        last_actual: Optional[List[float]] = None

        while time.monotonic() < deadline:
            actual = self.get_joints()
            last_actual = actual

            errors = [
                abs(actual_value - target_value)
                for actual_value, target_value
                in zip(actual, target)
            ]

            if all(error <= tolerance_deg for error in errors):
                consecutive += 1

                if consecutive >= stable_samples:
                    return actual
            else:
                consecutive = 0

            time.sleep(self.cfg.poll_interval_s)

        if last_actual is None:
            raise TimeoutError(
                "Motion timeout reached before a valid "
                "$AXIS_ACT sample was obtained."
            )

        errors = [
            abs(actual_value - target_value)
            for actual_value, target_value
            in zip(last_actual, target)
        ]

        raise TimeoutError(
            "Robot did not reach target within "
            f"{timeout_s:.1f} s. Last position: "
            f"{format_joints(last_actual)}. "
            "Maximum remaining error: "
            f"{max(errors):.3f} deg."
        )

    def move_joints(
        self,
        target: Sequence[float],
        *,
        wait: bool = True,
        timeout_s: Optional[float] = None
    ) -> List[float]:
        self._require_connection()

        target = self._validate_target_shape(target)
        current = self.get_joints()

        self._validate_joint_limits(target)
        self._validate_command_delta(current, target)

        deltas = [
            abs(target_value - current_value)
            for current_value, target_value
            in zip(current, target)
        ]

        largest_delta = max(deltas)

        if largest_delta < self.cfg.min_command_delta_deg:
            return current

        packet = self._make_packet(target)

        try:
            self.sock.sendall(packet)
        except OSError as exc:
            self.close()

            raise ConnectionError(
                "Failed to send EthernetKRL command: "
                f"{exc}"
            ) from exc

        if not wait:
            return list(target)

        return self.wait_until_reached(
            target,
            timeout_s=timeout_s
        )

    def move_joint_delta(
        self,
        axis: int,
        delta_deg: float,
        *,
        wait: bool = True,
        timeout_s: Optional[float] = None
    ) -> List[float]:
        if axis not in range(1, 7):
            raise ValueError(
                "axis must be an integer from 1 through 6"
            )

        delta_deg = float(delta_deg)

        if not math.isfinite(delta_deg):
            raise ValueError("delta_deg must be finite")

        current = self.get_joints()
        target = current.copy()
        target[axis - 1] += delta_deg

        return self.move_joints(
            target,
            wait=wait,
            timeout_s=timeout_s
        )


def format_joints(
    joints: Iterable[float]
) -> str:
    values = list(joints)

    return "  ".join(
        f"A{i}={value:9.3f} deg"
        for i, value in enumerate(values, start=1)
    )


def parse_six_floats(
    tokens: Sequence[str]
) -> List[float]:
    if len(tokens) != 6:
        raise ValueError(
            "Expected exactly six values: "
            "A1 A2 A3 A4 A5 A6"
        )

    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(
            "All six joint targets must be numbers."
        ) from exc

    return values


def interactive_shell(
    client: KukaClient
) -> None:
    print()
    print("Connected to KUKA.")
    print()
    print("Available commands:")
    print("  status")
    print("  delta <axis 1-6> <degrees>")
    print("  move <A1> <A2> <A3> <A4> <A5> <A6>")
    print("  quit")
    print()

    while True:
        try:
            line = input("kuka> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        parts = line.split()
        command = parts[0].lower()

        try:
            if command in {"q", "quit", "exit"}:
                break

            if command == "status":
                if len(parts) != 1:
                    print("Usage: status")
                    continue

                joints = client.get_joints()
                print(format_joints(joints))
                continue

            if command == "delta":
                if len(parts) != 3:
                    print(
                        "Usage: delta <axis 1-6> <degrees>"
                    )
                    continue

                axis = int(parts[1])
                delta = float(parts[2])

                before = client.get_joints()

                print(
                    "Before: ",
                    format_joints(before)
                )
                print(
                    f"Command: A{axis} {delta:+.3f} deg"
                )

                actual = client.move_joint_delta(
                    axis,
                    delta
                )

                print(
                    "Reached:",
                    format_joints(actual)
                )
                continue

            if command == "move":
                target = parse_six_floats(parts[1:])
                before = client.get_joints()

                print(
                    "Before: ",
                    format_joints(before)
                )
                print(
                    "Target: ",
                    format_joints(target)
                )

                actual = client.move_joints(target)

                print(
                    "Reached:",
                    format_joints(actual)
                )
                continue

            print("Unknown command.")
            print(
                "Use: status | delta | move | quit"
            )

        except (
            ValueError,
            RuntimeError,
            TimeoutError,
            ConnectionError,
            OSError
        ) as exc:
            print(f"ERROR: {exc}")

        except Exception as exc:
            print(
                "UNEXPECTED ERROR: "
                f"{type(exc).__name__}: {exc}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Persistent KUKA KR C4 "
            "EthernetKRL joint client"
        )
    )

    parser.add_argument(
        "--ip",
        default="192.0.2.1",
        help=(
            "KUKA controller IP "
            "(default: 192.0.2.1)"
        )
    )

    parser.add_argument(
        "--eki-port",
        type=int,
        default=54600,
        help=(
            "EthernetKRL TCP port "
            "(default: 54600)"
        )
    )

    parser.add_argument(
        "--varproxy-port",
        type=int,
        default=7000,
        help=(
            "KukaVarProxy port "
            "(default: 7000)"
        )
    )

    parser.add_argument(
        "--max-delta",
        type=float,
        default=5.0,
        help=(
            "Maximum allowed change per joint "
            "per command, degrees (default: 5.0)"
        )
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.20,
        help=(
            "Joint target tolerance, degrees "
            "(default: 0.20)"
        )
    )

    parser.add_argument(
        "--motion-timeout",
        type=float,
        default=60.0,
        help=(
            "Motion timeout, seconds "
            "(default: 60)"
        )
    )

    args = parser.parse_args()

    if args.max_delta <= 0:
        print(
            "ERROR: --max-delta must be greater than zero.",
            file=sys.stderr
        )
        return 2

    if args.tolerance <= 0:
        print(
            "ERROR: --tolerance must be greater than zero.",
            file=sys.stderr
        )
        return 2

    if args.motion_timeout <= 0:
        print(
            "ERROR: --motion-timeout must be greater than zero.",
            file=sys.stderr
        )
        return 2

    config = KukaConfig(
        robot_ip=args.ip,
        eki_port=args.eki_port,
        varproxy_port=args.varproxy_port,
        max_single_command_delta_deg=args.max_delta,
        joint_tolerance_deg=args.tolerance,
        motion_timeout_s=args.motion_timeout
    )

    client = KukaClient(config)

    try:
        print("Connecting:")
        print(
            f"  OpenShowVar: "
            f"{config.robot_ip}:{config.varproxy_port}"
        )
        print(
            f"  EthernetKRL: "
            f"{config.robot_ip}:{config.eki_port}"
        )

        client.connect()

        print("TCP CONNECTED")

        current = client.get_joints()

        print("Current:")
        print("  " + format_joints(current))

        interactive_shell(client)

    except KeyboardInterrupt:
        print()
        print("Interrupted by user.")
        return 130

    except Exception as exc:
        print(
            "FATAL: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr
        )
        return 1

    finally:
        client.close()
        print("TCP CLOSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
