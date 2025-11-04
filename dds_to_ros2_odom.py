#!/usr/bin/env python3
"""
dds_to_ros2_odom.py

Bridge Unitree SDK2 DDS → ROS 2:
  DDS subscribe:   /lf/odommodestate  (unitree_go/SportModeState)
  ROS 2 publish:   /Odometry          (nav_msgs/Odometry)

- Orientation (quat) copied from SportModeState.imu_state.quaternion (qw,qx,qy,qz) → Odometry (x,y,z,w).
- Position/velocity copied from SportModeState.{position,velocity}.
- Angular z velocity from SportModeState.yaw_speed; x,y angular vel set to 0.

Usage:
  # run with same DDS domain / iface your DDS bridge uses
  python3 dds_to_ros2_odom.py --iface lo --domain 1 \
      --dds-topic /lf/odommodestate --odom-topic /Odometry \
      --frame-id odom --child-frame-id base_link
"""

import argparse
import threading
import sys  # <-- added

# -------- Unitree DDS imports --------
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_ as DDS_SportModeState
from unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_ as DDS_SportModeState_default

# -------- ROS 2 imports --------
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from nav_msgs.msg import Odometry


class DdsToRos2Odom(Node):
    def __init__(self, dds_domain: int | None, dds_iface: str | None, dds_topic: str,
                 odom_topic: str, frame_id: str, child_frame_id: str,
                 pub_reliable: bool = True, log_every: int = 50):
        super().__init__('dds_to_ros2_odom')

        domain_str = str(dds_domain) if dds_domain is not None else "<default>"
        iface_str  = dds_iface if dds_iface is not None else "<default>"

        self.get_logger().info(
            f"Starting DDS→ROS2 Odometry bridge\n"
            f"  DDS:  domain={domain_str} iface={iface_str} topic={dds_topic}\n"
            f"  ROS2: topic={odom_topic} frame_id={frame_id} child_frame_id={child_frame_id}\n"
            f"  ROS2 Pub QoS: {'reliable' if pub_reliable else 'best_effort'} / volatile"
        )

        self.frame_id = frame_id
        self.child_frame_id = child_frame_id

        # ROS 2 publisher QoS (Odometry consumers often prefer RELIABLE; make it configurable)
        qos = QoSProfile(
            reliability = ReliabilityPolicy.RELIABLE if pub_reliable else ReliabilityPolicy.BEST_EFFORT,
            history     = HistoryPolicy.KEEP_LAST,
            depth       = 10,
            durability  = DurabilityPolicy.VOLATILE
        )
        self.pub = self.create_publisher(Odometry, odom_topic, qos)

        # Shared state between DDS callback and ROS timer
        self._lock = threading.Lock()
        self._last_dds: DDS_SportModeState_default | None = None
        self._rx = 0
        self._tx = 0
        self._log_every = max(1, log_every)

        # Init DDS subscriber (same procedure: no args -> default, else use domain/iface)
        if dds_domain is None or dds_iface is None:
            ChannelFactoryInitialize()
        else:
            ChannelFactoryInitialize(dds_domain, dds_iface)

        self._dds_sub = ChannelSubscriber(dds_topic, DDS_SportModeState)
        self._dds_sub.Init(self._on_dds_msg, 50)

        # Publish immediately on DDS arrivals via a short ROS timer
        self.create_timer(0.002, self._publish_latest)  # 500 Hz max; only publishes when new sample exists

        # Stats
        self.create_timer(2.0, self._print_stats)

    # ---------------- DDS callback (thread outside ROS executor) ----------------
    def _on_dds_msg(self, m: DDS_SportModeState_default):
        with self._lock:
            self._last_dds = m
            self._rx += 1

    # ---------------- ROS timer: convert latest DDS → Odometry and publish ----------------
    def _publish_latest(self):
        m = None
        with self._lock:
            m = self._last_dds
            self._last_dds = None

        if m is None:
            return

        odom = Odometry()
        now = self.get_clock().now()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = self.frame_id
        odom.child_frame_id  = self.child_frame_id

        try:
            # Position
            if len(m.position) >= 3:
                odom.pose.pose.position.x = float(m.position[0])
                odom.pose.pose.position.y = float(m.position[1])
                odom.pose.pose.position.z = float(m.position[2])

            # Orientation (SportModeState quaternion order: qw, qx, qy, qz)
            q = m.imu_state.quaternion
            if len(q) >= 4:
                qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
                odom.pose.pose.orientation.x = qx
                odom.pose.pose.orientation.y = qy
                odom.pose.pose.orientation.z = qz
                odom.pose.pose.orientation.w = qw

            # Linear velocity
            if len(m.velocity) >= 3:
                odom.twist.twist.linear.x = float(m.velocity[0])
                odom.twist.twist.linear.y = float(m.velocity[1])
                odom.twist.twist.linear.z = float(m.velocity[2])

            # Angular velocity: map yaw_speed → z
            odom.twist.twist.angular.x = 0.0
            odom.twist.twist.angular.y = 0.0
            odom.twist.twist.angular.z = float(getattr(m, "yaw_speed", 0.0))
        except Exception:
            pass

        self.pub.publish(odom)
        self._tx += 1

        if (self._tx % self._log_every) == 0:
            self.get_logger().info(
                f"[bridge] rx={self._rx} tx={self._tx}  "
                f"pos=({odom.pose.pose.position.x:+.3f},"
                f"{odom.pose.pose.position.y:+.3f},{odom.pose.pose.position.z:+.3f}) "
                f"yaw_rate={odom.twist.twist.angular.z:+.3f}"
            )

    def _print_stats(self):
        self.get_logger().info(
            f"[stats] rx={self._rx} tx={self._tx} ROS subs={self.pub.get_subscription_count()}"
        )


def main():
    ap = argparse.ArgumentParser(description="Bridge Unitree DDS SportModeState → ROS2 nav_msgs/Odometry")
    ap.add_argument("--domain", type=int, default=1, help="Unitree DDS domain id")
    ap.add_argument("--iface", default="lo", help="Unitree DDS interface (e.g., lo / eth0)")
    ap.add_argument("--dds-topic", default="/lf/odommodestate", help="DDS SportModeState input topic")
    ap.add_argument("--odom-topic", default="/Odometry", help="ROS 2 Odometry output topic")
    ap.add_argument("--frame-id", default="odom", help="Odometry header.frame_id")
    ap.add_argument("--child-frame-id", default="base_link", help="Odometry child_frame_id")
    ap.add_argument("--reliable-pub", action="store_true", help="Use RELIABLE QoS for ROS publisher (default: best-effort off)")
    ap.add_argument("--print-every", type=int, default=50, help="Log every N publishes")

    # Same procedure as other scripts:
    # - No CLI args at all -> ChannelFactoryInitialize() inside node (domain/iface = None)
    # - With any args      -> ChannelFactoryInitialize(domain, iface)
    if len(sys.argv) == 1:
        args = ap.parse_args([])   # just to get defaults for other options
        dds_domain = None
        dds_iface = None
    else:
        args = ap.parse_args()
        dds_domain = args.domain
        dds_iface = args.iface

    rclpy.init()
    node = DdsToRos2Odom(
        dds_domain=dds_domain,
        dds_iface=dds_iface,
        dds_topic=args.dds_topic,
        odom_topic=args.odom_topic,
        frame_id=args.frame_id,
        child_frame_id=args.child_frame_id,
        pub_reliable=args.reliable_pub,
        log_every=args.print_every
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    """
    USE:
    python3 dds_to_ros2_odom.py --iface lo --domain 1 --dds-topic /lf/odommodestate --odom-topic /Odometry --frame-id odom --child-frame-id base_link
    """
    main()
