#!/usr/bin/env python3
"""
drone_env.py
------------
CSE727 HW2 (Rev. 2) Part 2 - Task E (Obstacle Avoidance) Gymnasium Environment.

特點與規範符合度:
1. 控制頻率固定為 10 Hz (每步真實經過時間 0.1 s，使用 monotonic clock 迴圈 spin_once)，
   且每個 step 僅發布唯一一次 /simple_drone/cmd_vel。
2. 嚴格實作 Official Reset Procedure:
   (a) 關閉 posctrl 並發布全零 cmd_vel
   (b) 發布 /simple_drone/land 等待 /simple_drone/state == 0
   (c) 呼叫 Gazebo /reset_world 服務 (不使用 /reset_simulation)
   (d) 核心序列: /simple_drone/reset -> 0.5 s -> /simple_drone/takeoff -> 1.0 s，
       並確認 /simple_drone/state == 1 且位置回到原點附近空域。
3. 機體速度與角速度統一來自 /simple_drone/odom (30 Hz，機體座標系)。
4. 25 維純相對觀測向量 (Goal-relative 與 Heading-frame，無任何絕對世界座標)，
   整合前置相機 (/simple_drone/front/image_raw) 5 區障礙視覺特徵與聲納高度，
   並額外提供 0.5 m 尺度的近距離精細位置誤差，提升最終 0.3 m 收斂精度。
5. 9 個離散動作: [+x, -x, +y, -y, +z, -z, +yaw, -yaw, hold]；遠距離以水平 0.8 m/s 巡航加速穿越，
   中距離 (< 1.2 m) 與終點圈內 (< 0.4 m) 採三段式縮放精細速度，且仍大於參考擾動
   (drift 0.10 + noise 0.05) 上限，兼顧飛行效率與最終 0.3 m / 10 deg 鎖定精度。
6. 回合上限 600 步 (60 秒)，僅在碰撞、出界或姿態失控時提前終止，成功不提前結束；
   成功條件為無碰撞且最後 30 步維持距離 <= 0.3 m 且偏航角誤差 <= 10 度。
"""

import argparse
import math
import random
import time
from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Range
from std_msgs.msg import Bool, Empty, Int8
from std_srvs.srv import Empty as EmptySrv

try:
    from gazebo_msgs.msg import ContactsState
except ImportError:
    ContactsState = None

try:
    from gazebo_msgs.srv import DeleteEntity, SetEntityState, SpawnEntity
except ImportError:
    DeleteEntity = None
    SetEntityState = None
    SpawnEntity = None


# 與 part2/worlds/task_e.world 完全一致的靜態圓柱障礙物參數: (x, y, radius, height)
OBSTACLES = (
    (2.5, 0.0, 0.35, 4.0),
    (4.0, 1.8, 0.35, 4.0),
    (4.0, -1.8, 0.35, 4.0),
)

# 無人機碰撞半徑估計 (加上圓柱半徑 0.35 m 後，水平中心碰撞判定閾值為 0.65 m)
DRONE_COLLISION_RADIUS = 0.30

# 9 個離散動作表: (vx, vy, vz, wz) 於無人機 Heading Frame (遠距離巡航基準速度)
ACTION_TABLE = (
    (0.8, 0.0, 0.0, 0.0),   # 0: +x (前進)
    (-0.8, 0.0, 0.0, 0.0),  # 1: -x (後退)
    (0.0, 0.8, 0.0, 0.0),   # 2: +y (左移)
    (0.0, -0.8, 0.0, 0.0),  # 3: -y (右移)
    (0.0, 0.0, 0.5, 0.0),   # 4: +z (上升)
    (0.0, 0.0, -0.5, 0.0),  # 5: -z (下降)
    (0.0, 0.0, 0.0, 0.6),   # 6: +yaw (逆時針轉向)
    (0.0, 0.0, 0.0, -0.6),  # 7: -yaw (順時針轉向)
    (0.0, 0.0, 0.0, 0.0),   # 8: hold (懸停保持)
)


# 純視覺無碰撞目標標記 SDF (綠色球體 + 前向箭桿，不會觸發前置相機紅色遮罩亦無物理碰撞)
TARGET_MARKER_SDF = """<?xml version="1.0"?>
<sdf version="1.7">
  <model name="target_marker">
    <static>0</static>
    <link name="link">
      <gravity>0</gravity>
      <self_collide>0</self_collide>
      <enable_wind>0</enable_wind>
      <kinematic>0</kinematic>
      <inertial>
        <mass>0.001</mass>
        <inertia>
          <ixx>1e-05</ixx>
          <ixy>0</ixy>
          <ixz>0</ixz>
          <iyy>1e-05</iyy>
          <iyz>0</iyz>
          <izz>1e-05</izz>
        </inertia>
      </inertial>
      <visual name="sphere_visual">
        <geometry>
          <sphere>
            <radius>0.15</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.0 1.0 0.0 1.0</ambient>
          <diffuse>0.0 1.0 0.0 0.85</diffuse>
          <emissive>0.0 0.4 0.0 1.0</emissive>
        </material>
      </visual>
      <visual name="heading_visual">
        <pose>0.28 0 0 0 0 0</pose>
        <geometry>
          <box>
            <size>0.36 0.06 0.06</size>
          </box>
        </geometry>
        <material>
          <ambient>0.0 1.0 0.5 1.0</ambient>
          <diffuse>0.0 1.0 0.5 0.9</diffuse>
          <emissive>0.0 0.4 0.2 1.0</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def spin_for(node: Node, seconds: float) -> None:
    """以真實經過時間執行 ROS 2 callback 迴圈，避免高頻 topic 提前打斷等待。"""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        rclpy.spin_once(node, timeout_sec=left)


def wrap_angle(angle: float) -> float:
    """將角度正規化至 [-pi, pi) 區間 (rad)。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_euler(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """將單位四元數 (x, y, z, w) 轉換為尤拉角 (roll, pitch, yaw) (rad)。"""
    t0 = 2.0 * (qw * qx + qy * qz)
    t1 = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(t0, t1)

    t2 = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(t2)

    t3 = 2.0 * (qw * qz + qx * qy)
    t4 = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(t3, t4)
    return roll, pitch, yaw


class DroneROSNode(Node):
    """封裝 NSYSU Drone ROS 2 topic/service 通訊與感測資料同步。"""

    def __init__(self, node_name: str = 'task_e_drone_env'):
        super().__init__(node_name)

        # 狀態快取
        self.pos: Optional[np.ndarray] = None
        self.rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.body_vel: Optional[np.ndarray] = None
        self.body_ang_vel: Optional[np.ndarray] = None
        self.drone_state: Optional[int] = None
        self.sonar_range: float = 0.0

        self._latest_image_msg: Optional[Image] = None
        self._cached_front_sectors = np.zeros(5, dtype=np.float32)
        self._image_dirty = False

        self.bumper_contact = False
        self.episode_active = False

        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/simple_drone/cmd_vel', 10)
        self.takeoff_pub = self.create_publisher(Empty, '/simple_drone/takeoff', 10)
        self.land_pub = self.create_publisher(Empty, '/simple_drone/land', 10)
        self.reset_pub = self.create_publisher(Empty, '/simple_drone/reset', 10)
        self.posctrl_pub = self.create_publisher(Bool, '/simple_drone/posctrl', 10)

        # Service client
        self.reset_world_cli = self.create_client(EmptySrv, '/reset_world')
        self.set_entity_state_cli = (
            self.create_client(SetEntityState, '/gazebo/set_entity_state')
            if SetEntityState is not None
            else None
        )
        self.set_entity_state_fallback_cli = (
            self.create_client(SetEntityState, '/set_entity_state')
            if SetEntityState is not None
            else None
        )
        self.spawn_entity_cli = (
            self.create_client(SpawnEntity, '/spawn_entity')
            if SpawnEntity is not None
            else None
        )
        self.delete_entity_cli = (
            self.create_client(DeleteEntity, '/delete_entity')
            if DeleteEntity is not None
            else None
        )
        self._marker_spawned = False
        self._legacy_cleaned = False

        # Subscribers
        self.pose_sub = self.create_subscription(
            Pose, '/simple_drone/gt_pose', self._pose_cb, 10
        )
        self.odom_sub = self.create_subscription(
            Odometry, '/simple_drone/odom', self._odom_cb, 10
        )
        self.state_sub = self.create_subscription(
            Int8, '/simple_drone/state', self._state_cb, 10
        )

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sonar_sub = self.create_subscription(
            Range, '/simple_drone/sonar/out', self._sonar_cb, sensor_qos
        )
        self.front_cam_sub = self.create_subscription(
            Image, '/simple_drone/front/image_raw', self._image_cb, sensor_qos
        )

        if ContactsState is not None:
            self.bumper_sub = self.create_subscription(
                ContactsState, '/simple_drone/bumper_states', self._bumper_cb, 10
            )
        else:
            self.bumper_sub = None

        self._connected = False

    def _pose_cb(self, msg: Pose) -> None:
        self.pos = np.array(
            [msg.position.x, msg.position.y, msg.position.z], dtype=np.float64
        )
        self.rpy = quat_to_euler(
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w
        )

    def _odom_cb(self, msg: Odometry) -> None:
        lin = msg.twist.twist.linear
        ang = msg.twist.twist.angular
        self.body_vel = np.array([lin.x, lin.y, lin.z], dtype=np.float64)
        self.body_ang_vel = np.array([ang.x, ang.y, ang.z], dtype=np.float64)

    def _state_cb(self, msg: Int8) -> None:
        self.drone_state = int(msg.data)

    def _sonar_cb(self, msg: Range) -> None:
        val = float(msg.range)
        if math.isfinite(val):
            self.sonar_range = max(0.02, min(10.0, val))

    def _image_cb(self, msg: Image) -> None:
        # 延遲解碼: 先暫存最新影像，待需要取得 observation 時再降採樣計算
        self._latest_image_msg = msg
        self._image_dirty = True

    def _bumper_cb(self, msg) -> None:
        # 僅於回合進行中且已離地時判定接觸碰撞，排除地面起降接觸雜訊
        if (
            self.episode_active
            and self.pos is not None
            and self.pos[2] > 0.35
            and len(msg.states) > 0
        ):
            self.bumper_contact = True

    def get_front_sectors(self) -> np.ndarray:
        """從前置相機影像計算左至右 5 個水平視野區塊的紅色障礙物佔比 [0, 1]^5。"""
        if not self._image_dirty or self._latest_image_msg is None:
            return self._cached_front_sectors

        msg = self._latest_image_msg
        self._image_dirty = False

        if msg.height <= 0 or msg.width <= 0 or len(msg.data) == 0:
            return self._cached_front_sectors

        channels = msg.step // msg.width if msg.step >= msg.width * 3 else 3
        if channels not in (3, 4):
            return self._cached_front_sectors

        arr = np.frombuffer(msg.data, dtype=np.uint8)
        expected = msg.height * msg.width * channels
        if len(arr) == expected:
            img = arr.reshape((msg.height, msg.width, channels))
        elif len(arr) >= msg.height * msg.step:
            img = arr[: msg.height * msg.step].reshape((msg.height, msg.step))
            img = img[:, : msg.width * channels].reshape((msg.height, msg.width, channels))
        else:
            return self._cached_front_sectors

        sub = img[::4, ::4, :]
        encoding = msg.encoding.lower()
        if 'bgr' in encoding:
            r = sub[:, :, 2].astype(np.int16)
            g = sub[:, :, 1].astype(np.int16)
            b = sub[:, :, 0].astype(np.int16)
        else:
            r = sub[:, :, 0].astype(np.int16)
            g = sub[:, :, 1].astype(np.int16)
            b = sub[:, :, 2].astype(np.int16)

        red_mask = ((r - np.maximum(g, b)) > 40) & (r > 80)
        sectors = [float(np.mean(sec)) for sec in np.array_split(red_mask, 5, axis=1)]
        self._cached_front_sectors = np.asarray(sectors, dtype=np.float32)
        return self._cached_front_sectors

    def wait_for_connections(self) -> None:
        """首次重置前等待所有指令 Publisher 配對成功、/reset_world 就緒與核心話題回傳資料。"""
        if self._connected:
            return

        pubs = [self.cmd_vel_pub, self.takeoff_pub, self.land_pub, self.reset_pub]
        while any(pub.get_subscription_count() == 0 for pub in pubs):
            spin_for(self, 0.1)

        while not self.reset_world_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /reset_world service...')

        while (
            self.pos is None
            or self.body_vel is None
            or self.drone_state is None
        ):
            spin_for(self, 0.05)

        self._connected = True

    def publish_velocity(self, vx: float, vy: float, vz: float, wz: float) -> None:
        """發布單次 Twist 指令至 /simple_drone/cmd_vel。"""
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.linear.z = float(vz)
        msg.angular.x = 0.0
        msg.angular.y = 0.0
        msg.angular.z = float(wz)
        self.cmd_vel_pub.publish(msg)

    def _call_service_result(
        self,
        client,
        request,
        timeout_sec: float = 1.5,
        wait_sec: float = 0.5,
    ):
        """非阻塞呼叫 ROS 2 Service 並回傳 Response 物件 (逾時或不可用回傳 None)。"""
        if client is None or not client.wait_for_service(timeout_sec=wait_sec):
            return None
        future = client.call_async(request)
        deadline = time.monotonic() + timeout_sec
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not future.done():
            return None
        return future.result()

    def _call_service_with_timeout(self, client, request, timeout_sec: float = 1.5) -> bool:
        """非阻塞呼叫 ROS 2 Service 並以真實時間逾時保護避免卡死。"""
        return self._call_service_result(client, request, timeout_sec=timeout_sec) is not None

    def _set_marker_pose(self, x: float, y: float, z: float, yaw: float) -> bool:
        """透過 SetEntityState 移動單一 target_marker 實體。"""
        if SetEntityState is None:
            return False
        req = SetEntityState.Request()
        req.state.name = 'target_marker'
        req.state.reference_frame = 'world'
        req.state.pose.position.x = float(x)
        req.state.pose.position.y = float(y)
        req.state.pose.position.z = float(z)
        req.state.pose.orientation.x = 0.0
        req.state.pose.orientation.y = 0.0
        req.state.pose.orientation.z = math.sin(yaw / 2.0)
        req.state.pose.orientation.w = math.cos(yaw / 2.0)
        req.state.twist.linear.x = 0.0
        req.state.twist.linear.y = 0.0
        req.state.twist.linear.z = 0.0
        req.state.twist.angular.x = 0.0
        req.state.twist.angular.y = 0.0
        req.state.twist.angular.z = 0.0
        for cli, wait_sec in (
            (self.set_entity_state_cli, 0.25),
            (self.set_entity_state_fallback_cli, 0.1),
        ):
            if cli is None:
                continue
            res = self._call_service_result(cli, req, timeout_sec=1.0, wait_sec=wait_sec)
            if res is not None:
                return bool(getattr(res, 'success', False))
        return False

    def _cleanup_legacy_markers(self) -> None:
        """僅於首次更新時清理舊版殘留的 target_marker_1..6，避免重複視覺殘留。"""
        if self._legacy_cleaned:
            return
        self._legacy_cleaned = True
        if self.delete_entity_cli is None or DeleteEntity is None:
            return
        if not self.delete_entity_cli.wait_for_service(timeout_sec=0.2):
            return
        for idx in range(1, 7):
            req = DeleteEntity.Request()
            req.name = f'target_marker_{idx}'
            self._call_service_result(
                self.delete_entity_cli, req, timeout_sec=0.2, wait_sec=0.05
            )

    def remove_target_marker(self) -> None:
        """將目標點標記移回地下隱藏，若環境未提供 SetEntityState 則回退移除後備生成標記。"""
        if self._set_marker_pose(0.0, 0.0, -10.0, 0.0):
            return
        if (
            self._marker_spawned
            and self.delete_entity_cli is not None
            and DeleteEntity is not None
        ):
            req = DeleteEntity.Request()
            req.name = 'target_marker'
            self._call_service_with_timeout(self.delete_entity_cli, req, timeout_sec=1.0)
            self._marker_spawned = False

    def update_target_marker(self, target: np.ndarray, target_yaw: float) -> None:
        """將單一無碰撞綠色目標標記移動至目標點 (x, y, z) 與目標偏航角。"""
        self._cleanup_legacy_markers()
        tx = float(target[0])
        ty = float(target[1])
        tz = float(target[2])
        tyaw = float(target_yaw)
        if self._set_marker_pose(tx, ty, tz, tyaw):
            return

        # 後備路徑：若 world 尚未重啟或場景無預置 target_marker，僅嘗試生成一次避免重複
        if (
            not self._marker_spawned
            and self.spawn_entity_cli is not None
            and SpawnEntity is not None
        ):
            req = SpawnEntity.Request()
            req.name = 'target_marker'
            req.xml = TARGET_MARKER_SDF
            req.reference_frame = 'world'
            req.initial_pose.position.x = tx
            req.initial_pose.position.y = ty
            req.initial_pose.position.z = tz
            req.initial_pose.orientation.x = 0.0
            req.initial_pose.orientation.y = 0.0
            req.initial_pose.orientation.z = math.sin(tyaw / 2.0)
            req.initial_pose.orientation.w = math.cos(tyaw / 2.0)
            if self._call_service_with_timeout(self.spawn_entity_cli, req, timeout_sec=1.5):
                self._marker_spawned = True

    def official_reset(
        self,
        max_retries: int = 5,
        marker_pose: Optional[tuple[np.ndarray, float]] = None,
    ) -> None:
        """
        執行 Rev. 2 / Errata 官方 4 步驟重置流程:
        1. 切換至 Normal mode 並發布全零 Twist 於 /simple_drone/cmd_vel
        2. 發布 /simple_drone/land 並等待 /simple_drone/state == 0
        3. 呼叫 Gazebo /reset_world 服務 (若有 marker_pose 則於核心序列前更新目標視覺標記)
        4. 核心序列: reset -> wait 0.5 s -> takeoff -> wait 1.0 s
        """
        self.wait_for_connections()
        self.episode_active = False

        for attempt in range(1, max_retries + 1):
            # Step 1: 確保處於一般速度模式並清除殘留速度指令
            posctrl_msg = Bool()
            posctrl_msg.data = False
            self.posctrl_pub.publish(posctrl_msg)
            self.publish_velocity(0.0, 0.0, 0.0, 0.0)

            # Step 2: 降落並等待 state == 0 (landed)
            self.land_pub.publish(Empty())
            land_start = time.monotonic()
            while self.drone_state != 0:
                spin_for(self, 0.05)
                if time.monotonic() - land_start > 2.0:
                    self.land_pub.publish(Empty())
                    land_start = time.monotonic()

            # Step 3: 呼叫 /reset_world 回到初始生成點
            future = self.reset_world_cli.call_async(EmptySrv.Request())
            while not future.done():
                rclpy.spin_once(self, timeout_sec=0.05)
            spin_for(self, 0.1)

            # 核心序列前更新視覺目標標記 (僅視覺效果，不影響核心序列順序)
            if marker_pose is not None:
                self.update_target_marker(marker_pose[0], marker_pose[1])

            # Step 4: 核心序列 (內部與之後不增刪或調換任何指令)
            self.reset_pub.publish(Empty())
            spin_for(self, 0.5)
            self.takeoff_pub.publish(Empty())
            spin_for(self, 1.0)

            # 驗證已升空至起飛點上方且狀態為 1 (flying)
            if (
                self.drone_state == 1
                and self.pos is not None
                and self.pos[2] > 0.1
                and math.hypot(self.pos[0], self.pos[1]) < 1.0
            ):
                self.bumper_contact = False
                return

            self.get_logger().warn(
                f'Official reset verification failed '
                f'(state={self.drone_state}, pos={self.pos}), '
                f'retrying ({attempt}/{max_retries})...'
            )

        raise RuntimeError(
            'Official reset procedure failed to reach flying state (state=1) after retries.'
        )


class DroneObstacleEnv(gym.Env):
    """Task E (Obstacle Avoidance) Gymnasium 環境，支援穩定訓練與確定性評測。"""

    metadata = {'render_modes': []}

    def __init__(
        self,
        ros_node: Optional[DroneROSNode] = None,
        max_steps: int = 600,
        step_dt: float = 0.1,
        show_target: bool = False,
        use_obstacles: bool = True,
        one_obstacle: bool = False,
    ):
        super().__init__()

        self._owns_rclpy = ros_node is None
        if ros_node is None:
            if not rclpy.ok():
                rclpy.init()
            self.ros = DroneROSNode()
        else:
            self.ros = ros_node

        self.max_steps = max_steps
        self.step_dt = step_dt
        self.show_target = show_target
        # Stage 1 無障礙課程學習時可設為 False；Stage 2a 單柱訓練時 one_obstacle=True
        self.use_obstacles = bool(use_obstacles)
        self.one_obstacle = bool(one_obstacle)
        if not self.use_obstacles:
            self.active_obstacles = ()
        elif self.one_obstacle:
            self.active_obstacles = OBSTACLES[:1]
        else:
            self.active_obstacles = OBSTACLES

        # 離散動作空間: 9 個基本速度/偏航率指令
        self.action_space = spaces.Discrete(len(ACTION_TABLE))

        # 25 維相對目標與感知特徵向量 (v8: 還原 v3 穩定 25 維觀測空間)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(25,), dtype=np.float32
        )

        # 回合動態狀態
        self.target = np.array([6.0, 0.0, 2.0], dtype=np.float64)
        self.target_yaw = 0.0
        self.step_count = 0
        self.prev_dist = 0.0
        self.prev_abs_yaw_err = 0.0
        self.prev_horiz_dist = 0.0
        self.prev_abs_bearing_err = 0.0
        self.prev_clear = 3.0
        self.prev_abs_obs_left = 0.0
        self.prev_front_center = 0.0
        self.consecutive_in_zone = 0
        self.max_consecutive_in_zone = 0
        self.final_30_in_zone = True
        self.episode_collided = False

    def _sample_target(self) -> tuple[np.ndarray, float]:
        """從 self.np_random 在障礙物後方安全區域抽樣目標位置與目標偏航角。"""
        for _ in range(100):
            tx = float(self.np_random.uniform(5.2, 7.0))
            ty = float(self.np_random.uniform(-2.2, 2.2))
            tz = float(self.np_random.uniform(1.0, 3.0))
            if all(math.hypot(tx - ox, ty - oy) >= 1.2 for ox, oy, _, _ in OBSTACLES):
                target_yaw = float(self.np_random.uniform(-math.pi, math.pi))
                return np.array([tx, ty, tz], dtype=np.float64), target_yaw

        target_yaw = float(self.np_random.uniform(-math.pi, math.pi))
        return np.array([6.0, 0.0, 2.0], dtype=np.float64), target_yaw

    @staticmethod
    def _world_to_heading(dx: float, dy: float, yaw: float) -> tuple[float, float]:
        """將水平平面相對向量由世界座標旋轉至無人機 Heading Frame (前/+x, 左/+y)。"""
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        fwd = cos_y * dx + sin_y * dy
        left = -sin_y * dx + cos_y * dy
        return fwd, left

    def _compute_metrics(self) -> dict:
        """依據目前感測狀態計算目標誤差、機體速度、視覺扇區與最近障礙物相對資訊。"""
        pos = self.ros.pos if self.ros.pos is not None else np.zeros(3, dtype=np.float64)
        roll, pitch, yaw = self.ros.rpy
        body_vel = (
            self.ros.body_vel
            if self.ros.body_vel is not None
            else np.zeros(3, dtype=np.float64)
        )
        body_ang_vel = (
            self.ros.body_ang_vel
            if self.ros.body_ang_vel is not None
            else np.zeros(3, dtype=np.float64)
        )

        diff = self.target - pos
        curr_dist = float(np.linalg.norm(diff))
        err_fwd, err_left = self._world_to_heading(float(diff[0]), float(diff[1]), yaw)
        err_z = float(diff[2])
        yaw_err = wrap_angle(self.target_yaw - yaw)
        # 水平距離與目標方位角誤差 (目標相對於機頭方向的角度)
        horiz_dist = math.hypot(err_fwd, err_left)
        bearing_err = math.atan2(err_left, err_fwd) if horiz_dist > 1e-6 else 0.0

        # 尋找表面淨距最近的障礙物並轉入 Heading Frame (無障礙課程訓練時回傳安全空域值)
        if self.active_obstacles:
            nearest_obs = self.active_obstacles[0]
            nearest_clear = float('inf')
            for obs in self.active_obstacles:
                ox, oy, obs_r, _ = obs
                clear = math.hypot(ox - pos[0], oy - pos[1]) - (obs_r + DRONE_COLLISION_RADIUS)
                if clear < nearest_clear:
                    nearest_clear = clear
                    nearest_obs = obs

            obs_fwd, obs_left = self._world_to_heading(
                nearest_obs[0] - float(pos[0]),
                nearest_obs[1] - float(pos[1]),
                yaw,
            )
        else:
            nearest_clear = 3.0
            obs_fwd = 0.0
            obs_left = 0.0

        return {
            'pos': pos,
            'roll': roll,
            'pitch': pitch,
            'yaw': yaw,
            'body_vel': body_vel,
            'body_ang_vel': body_ang_vel,
            'curr_dist': curr_dist,
            'err_fwd': err_fwd,
            'err_left': err_left,
            'err_z': err_z,
            'yaw_err': yaw_err,
            'horiz_dist': horiz_dist,
            'bearing_err': bearing_err,
            'sonar_range': self.ros.sonar_range,
            'front_sectors': self.ros.get_front_sectors(),
            'obs_fwd': obs_fwd,
            'obs_left': obs_left,
            'nearest_clear': nearest_clear,
        }

    def _build_obs(self, m: dict) -> np.ndarray:
        """組裝 25 維相對目標與障礙物感知向量，並裁切於觀測空間邊界內。"""
        body_vel = np.clip(m['body_vel'], -5.0, 5.0)
        wz_body = float(np.clip(m['body_ang_vel'][2], -5.0, 5.0))
        front = m['front_sectors']

        obs = np.array(
            [
                m['err_fwd'] / 5.0,
                m['err_left'] / 5.0,
                m['err_z'] / 3.0,
                m['curr_dist'] / 5.0,
                m['yaw_err'] / math.pi,
                math.sin(m['yaw_err']),
                math.cos(m['yaw_err']),
                float(body_vel[0]),
                float(body_vel[1]),
                float(body_vel[2]),
                wz_body,
                m['roll'] / (math.pi / 3.0),
                m['pitch'] / (math.pi / 3.0),
                m['sonar_range'] / 6.0,
                float(front[0]),
                float(front[1]),
                float(front[2]),
                float(front[3]),
                float(front[4]),
                m['obs_fwd'] / 3.0,
                m['obs_left'] / 3.0,
                m['nearest_clear'] / 3.0,
                # 近距離精細誤差 (0.5 m 尺度，裁切至 [-1, 1])，強化 0.3 m 內的位置解析度
                float(np.clip(m['err_fwd'] / 0.5, -1.0, 1.0)),
                float(np.clip(m['err_left'] / 0.5, -1.0, 1.0)),
                float(np.clip(m['err_z'] / 0.5, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -10.0, 10.0)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        # 先決定本回合目標座標，以便官方重置在核心序列前同步更新視覺標記
        if options is not None and 'target' in options:
            self.target = np.asarray(options['target'], dtype=np.float64)
            self.target_yaw = float(options.get('target_yaw', 0.0))
        else:
            self.target, self.target_yaw = self._sample_target()

        # 執行官方 4 步驟重置並等待升空完成
        marker_pose = (self.target, self.target_yaw) if self.show_target else None
        self.ros.official_reset(marker_pose=marker_pose)

        self.step_count = 0
        self.consecutive_in_zone = 0
        self.max_consecutive_in_zone = 0
        self.final_30_in_zone = True
        self.episode_collided = False
        self.ros.bumper_contact = False
        self.ros.episode_active = True

        m = self._compute_metrics()
        self.prev_dist = m['curr_dist']
        self.prev_abs_yaw_err = abs(m['yaw_err'])
        self.prev_horiz_dist = m['horiz_dist']
        self.prev_abs_bearing_err = abs(m['bearing_err'])
        self.prev_clear = m['nearest_clear']
        self.prev_abs_obs_left = abs(m['obs_left'])

        obs = self._build_obs(m)
        info = {
            'target': self.target.copy(),
            'target_yaw_deg': math.degrees(self.target_yaw),
            'dist_to_goal': m['curr_dist'],
            'yaw_err_deg': math.degrees(abs(m['yaw_err'])),
        }
        return obs, info

    def step(self, action: int):
        act_idx = int(action)
        vx, vy, vz, wz = ACTION_TABLE[act_idx]

        # 三段式自適應步幅 (v8)：完全維持 v3 的 9 維離散動作與遠距 0.8 m/s 原速，
        # 僅於終點區 (< 0.4 m) 保留 v5 驗證有效的 wz *= 0.60 (0.36 rad/s) 消除大角度轉頭超時；
        # 最小縮放後水平 0.20 m/s、垂直 0.25 m/s 與偏航 0.36 rad/s 皆大於參考擾動上限 (0.15)
        if self.prev_dist < 0.4:
            vx *= 0.25
            vy *= 0.25
            vz *= 0.50
            wz *= 0.60
        elif self.prev_dist < 1.2:
            vx *= 0.50
            vy *= 0.50
            vz *= 0.70
            wz *= 0.75

        # 每個控制步長僅發布 1 次 cmd_vel，並以真實經過時間 0.1 s 等待物理更新
        self.ros.publish_velocity(vx, vy, vz, wz)
        spin_for(self.ros, self.step_dt)

        self.step_count += 1
        m = self._compute_metrics()
        obs = self._build_obs(m)

        pos = m['pos']
        curr_dist = m['curr_dist']
        curr_abs_yaw_err = abs(m['yaw_err'])
        nearest_clear = m['nearest_clear']
        front_sectors = m['front_sectors']

        # 幾何圓柱碰撞與 Gazebo 碰撞感測器判定
        obs_collision = any(
            math.hypot(ox - pos[0], oy - pos[1]) <= (obs_r + DRONE_COLLISION_RADIUS)
            and pos[2] <= (obs_h + 0.1)
            for ox, oy, obs_r, obs_h in self.active_obstacles
        )
        collision = bool(obs_collision or self.ros.bumper_contact)
        out_of_bounds = bool(
            abs(pos[0]) > 10.0
            or abs(pos[1]) > 10.0
            or pos[2] < 0.2
            or pos[2] > 6.0
        )
        attitude_loss = bool(
            abs(m['roll']) > (math.pi / 3.0)
            or abs(m['pitch']) > (math.pi / 3.0)
        )

        # 更新最後 30 步與最長連續目標區保持狀態
        in_goal_zone = bool(
            curr_dist <= 0.30 and curr_abs_yaw_err <= math.radians(10.0)
        )
        if in_goal_zone:
            self.consecutive_in_zone += 1
            if self.consecutive_in_zone > self.max_consecutive_in_zone:
                self.max_consecutive_in_zone = self.consecutive_in_zone
        else:
            self.consecutive_in_zone = 0

        if self.step_count > (self.max_steps - 30) and not in_goal_zone:
            self.final_30_in_zone = False

        # 判定終止條件與抗 Reward Hacking 獎勵函數
        termination_reason = 'running'
        if collision or out_of_bounds or attitude_loss:
            self.ros.episode_active = False
            if collision:
                self.episode_collided = True
                termination_reason = 'collision'
            elif out_of_bounds:
                termination_reason = 'out_of_bounds'
            else:
                termination_reason = 'attitude_loss'

            reward = -100.0
            terminated = True
            truncated = False
        else:
            # 1. 距離進度 (勢能差分)：遠距離給予 15x 明確推進，近距離 (< 1.5 m) 強化至 40x 引導精準進圈
            reward = 15.0 * (self.prev_dist - curr_dist)
            if curr_dist < 1.5 and self.prev_dist < 1.5:
                reward += 25.0 * (self.prev_dist - curr_dist)

            # 2. 橫向切線繞柱與動態避障 (v3/v6 穩定避障版)：
            #    當障礙物擋在前方通道 (-0.15 < obs_fwd < 2.0 且 |obs_left| < 0.85) 時，
            #    明確獎勵左右橫移把障礙物往視野兩側推開 (|obs_left| 變大)，並懲罰柱前按後退 (-x) 搖晃
            curr_abs_obs_left = abs(m['obs_left'])
            if -0.15 < m['obs_fwd'] < 2.0 and curr_abs_obs_left < 0.85:
                lat_delta = curr_abs_obs_left - self.prev_abs_obs_left
                if act_idx in (2, 3) and lat_delta > 0.0:
                    reward += 12.0 * lat_delta
                elif act_idx == 1 and nearest_clear < 0.80:
                    reward -= 0.30

            if nearest_clear < 0.55 and m['obs_fwd'] > -0.15:
                clear_delta = nearest_clear - self.prev_clear
                if clear_delta < 0.0:
                    # 持續朝柱子逼近時給予動態減速懲罰 (維持 0.55 m 提早預警)
                    reward -= 6.0 * (-clear_delta)

            if nearest_clear < 0.35:
                reward -= 1.0 * ((0.35 - max(0.0, nearest_clear)) / 0.35) ** 2

            # 3. 偏航角對齊：全程統一朝 target_yaw 對齊 (遠距離 1.5x、近距離 6.0x)，避免柱前為刷方位角而原地自轉
            yaw_delta = self.prev_abs_yaw_err - curr_abs_yaw_err
            if curr_dist < 1.5 and self.prev_dist < 1.5:
                reward += 6.0 * yaw_delta
            else:
                reward += 1.5 * yaw_delta
                if act_idx in (6, 7) and curr_abs_yaw_err < math.radians(25.0):
                    # 遠距離角度已大致對齊時，抑制無意義連續轉頭動作
                    reward -= 0.05

            # 4. 成功區獎勵梯隊：進 0.30 m 先給穩定保底分並平滑引導轉正至 10 度內；圈外扣時間分 (-0.05)
            #    (出界/碰撞 -100 遠大於整回合時間成本 -30，關閉提早離場漏洞)
            if in_goal_zone:
                reward += 4.5
                if act_idx == 8:
                    reward += 0.5
            elif curr_dist <= 0.30:
                reward += 1.0 + 1.5 * (1.0 - curr_abs_yaw_err / math.pi)
            else:
                reward -= 0.05

            terminated = False
            truncated = self.step_count >= self.max_steps
            if truncated:
                self.ros.episode_active = False
                termination_reason = 'horizon_complete'

        self.prev_dist = curr_dist
        self.prev_abs_yaw_err = curr_abs_yaw_err
        self.prev_horiz_dist = m['horiz_dist']
        self.prev_abs_bearing_err = abs(m['bearing_err'])
        self.prev_clear = nearest_clear
        self.prev_abs_obs_left = abs(m['obs_left'])

        is_success = bool(
            (not self.episode_collided)
            and (not terminated)
            and (self.step_count >= self.max_steps)
            and self.final_30_in_zone
        )
        any_3s_success = bool(
            (not self.episode_collided) and (self.max_consecutive_in_zone >= 30)
        )

        info = {
            'is_success': is_success,
            'any_3s_success': any_3s_success,
            'collision': self.episode_collided,
            'out_of_bounds': out_of_bounds,
            'attitude_loss': attitude_loss,
            'termination_reason': termination_reason,
            'dist_to_goal': curr_dist,
            'yaw_err_deg': math.degrees(curr_abs_yaw_err),
            'nearest_obs_clear': nearest_clear,
            'in_goal_zone': in_goal_zone,
            'consecutive_in_zone': self.consecutive_in_zone,
            'max_consecutive_in_zone': self.max_consecutive_in_zone,
            'step_count': self.step_count,
            'target': self.target.copy(),
            'target_yaw_deg': math.degrees(self.target_yaw),
        }
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        self.ros.episode_active = False
        if rclpy.ok():
            try:
                self.ros.publish_velocity(0.0, 0.0, 0.0, 0.0)
                if self.show_target:
                    self.ros.remove_target_marker()
            except Exception:
                pass
            if self._owns_rclpy:
                self.ros.destroy_node()
                rclpy.shutdown()
        super().close()


def _parse_smoke_args():
    parser = argparse.ArgumentParser(description='Smoke test for Task E DroneObstacleEnv')
    parser.add_argument('--episodes', type=int, default=1, help='測試回合數')
    parser.add_argument('--steps', type=int, default=50, help='每回合最大步數')
    parser.add_argument('--seed', type=int, default=42, help='隨機種子')
    parser.add_argument('--show-target', action='store_true', help='於 Gazebo 顯示綠色目標標記')
    return parser.parse_args()


def main() -> None:
    """獨立煙霧測試入口: 驗證 Reset、感測器讀取與 10 Hz Step 運作正常。"""
    args = _parse_smoke_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    env = DroneObstacleEnv(max_steps=args.steps, show_target=args.show_target)
    try:
        for ep in range(1, args.episodes + 1):
            obs, info = env.reset(seed=args.seed + ep - 1)
            print(
                f'[Episode {ep}] Reset OK | obs shape={obs.shape} | '
                f'target={np.round(info["target"], 2)} | '
                f'target_yaw={info["target_yaw_deg"]:.1f} deg | '
                f'front_sectors={np.round(obs[14:19], 3)}'
            )
            ep_reward = 0.0
            for step in range(1, args.steps + 1):
                action = int(env.action_space.sample())
                obs, reward, terminated, truncated, step_info = env.step(action)
                ep_reward += reward
                if step % 10 == 0 or terminated or truncated:
                    print(
                        f'  step={step:3d} | act={action} | r={reward:6.2f} | '
                        f'dist={step_info["dist_to_goal"]:.2f}m | '
                        f'clear={step_info["nearest_obs_clear"]:.2f}m | '
                        f'reason={step_info["termination_reason"]}'
                    )
                if terminated or truncated:
                    break
            print(f'[Episode {ep}] Finished | total_reward={ep_reward:.2f}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
