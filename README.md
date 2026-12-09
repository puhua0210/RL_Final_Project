# 四旋翼無人機強化學習避障專案 (Task E — Dueling Double DQN)

本專案為 ROS 2 Iron + Gazebo Classic (NSYSU Drone) 模擬環境下的四旋翼避障與定點懸停實作，採用自定義 **Dueling Double DQN (`D3QN`)** 完成 **Task E (Obstacle Avoidance)**。本倉庫整理最終定案版本 (`v8`) 的程式碼、模型、評測紀錄與策略分析，供同學重現 Demo、討論作法與撰寫報告參考。

---

## 快速 Demo 步驟 (有畫面 GUI + 綠色目標標記)

> **前置條件**：請先準備課程官方模擬器環境 ([NSYSU-ARL/Assignment2](https://github.com/NSYSU-ARL/Assignment2) Docker 容器)，並將本專案放進掛載到容器的目錄 (例如 `/ros2_ws/my_code/RL_Final_Project`)。  
> **擾動設定**：本專案與作業共用同一組參考擾動 (`motionSmallNoise=0.05`, `motionDriftNoise=0.10`, `motionDriftNoiseTime=5.0`)，若你的容器已依 HW2 Part 1 設定過 `drone.yaml` 則完全相同，無須再更動。

### 1. 開啟兩個視窗進入容器與 VNC 畫面
- **主機端 (開兩個終端機)**：
  - 視窗 1 啟動並進入容器：
    ```bash
    ./run_docker.sh
    ```
  - 視窗 2 進入同一個運行中的容器 (或同樣執行 `./run_docker.sh`)：
    ```bash
    docker exec -it nsysu_drone_vnc bash
    ```
- **連線 VNC 觀看畫面**：開啟 TurboVNC Viewer 連線至 `localhost:5901` (密碼 `nsysudrone`)。
- **安裝固定版本套件 (首次執行)**：
  ```bash
  pip install -r /ros2_ws/my_code/RL_Final_Project/requirements.txt
  ```

### 2. 啟動 Gazebo GUI 與執行 Demo
- **視窗 1** (啟動含 3 根紅柱的 `task_e.world` 畫面)：
  ```bash
  GALLIUM_DRIVER=d3d12 ros2 launch nsysu_drone_bringup nsysu_drone_bringup.launch.py \
    world:=/ros2_ws/my_code/RL_Final_Project/part2/worlds/task_e.world
  ```
  *(若於純 Linux NVIDIA 環境，亦可改用 `launch_drone world:=/ros2_ws/my_code/RL_Final_Project/part2/worlds/task_e.world`)*

- **視窗 2** (執行 5 回合確定性 Demo，會於 Gazebo 顯示綠色目標球體，隨時可 `Ctrl+C` 停止)：
  ```bash
  cd /ros2_ws/my_code/RL_Final_Project/part2
  python3 test.py --model models/best_model.zip --episodes 5 --seed 42 --show-target --verbose
  ```
  *(若想測試其他隨機目標點，可將 `--seed 42` 改為 `--seed 123` 或任意整數。)*

---

## 最終成績總覽 (`v8` 確定性評測)

在開啟參考擾動 (`motionSmallNoise=0.05`, `motionDriftNoise=0.10`, `Time=5.0 s`)、3 根靜態紅柱障礙 (`task_e.world`) 與 600 步 (60 s) 標準協定下，100 回合確定性評測結果如下：

| 測試項目 | 隨機種子 | 成功率 | 碰撞率 | 出界率 | 平均獎勵 | 平均終點距離 / 偏航誤差 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 古典 P 控制器基準 (`fly_straight`) | `seed=42` (20 ep) | `0.0%` (`0/20`) | `95.0%` | `0.0%` | N/A | `3.870 m` / `103.7°` |
| **D3QN `v8` (最終定案)** | `seed=42` (100 ep) | **`83.0%` (`83/100`)** | **`13.0%`** | **`0.0%`** | **`+1755.57`** | `0.547 m` / `12.7°` |
| **D3QN `v8` (跨種子驗證)** | `seed=123` (100 ep) | **`82.0%` (`82/100`)** | **`10.0%`** | `4.0%` | **`+1749.80`** | `0.658 m` / `13.8°` |

---

## 資料夾結構與閱讀建議

```text
RL_Final_Project/
├── README.md                          # 本說明文件 (含快速 GUI Demo 步驟)
├── requirements.txt                   # 固定版本 Python 相依套件
└── part2/
    ├── report.md                      # 完整策略設計、獎勵公式與 v1~v8 歷代演進紀錄 (建議優先閱讀)
    ├── drone_env.py                   # Gymnasium Task E 環境 (25 維相對觀測、Discrete(9)、官方 4 步驟重置)
    ├── d3qn.py                        # Dueling Double DQN 實作 (基於 Stable-Baselines3 擴充)
    ├── train.py                       # 訓練腳本 (支援 Replay Buffer 續訓、Checkpoint 與 MA30 曲線繪製)
    ├── test.py                        # 標準化確定性評測腳本
    ├── worlds/                        # Gazebo 世界檔 (task_e.world 為 3 柱正式場景)
    ├── config/                        # plugin_params.yaml (記錄訓練與測試之擾動參數)
    ├── models/                        # best_model.zip (v8 最佳權重，存於 374,801 步)
    └── logs/                          # 訓練過程 CSV、training_curve.png 與雙種子 100 回合評測結果
```

> **快速閱讀建議**：如果想直接了解「為什麼這樣設計獎勵、哪些坑踩過沒效、怎麼從 `0%` 迭代到 `83%`」，請直接先看 [`part2/report.md`](part2/report.md)。

---

## 核心作法與歷代試錯重點

1. **觀測空間 (`25` 維純目標相對向量)**：
   - 全部轉到無人機 Heading Frame，不輸入絕對世界座標；速度改讀 `/simple_drone/odom` (避開 `gt_vel` 座標系旋轉錯誤)。
   - 除了目標誤差、機體速度、姿態、聲納與前視相機 5 格紅柱佔比外，額外加入最近柱子相對座標與**放大 10 倍的 `0.5 m` 近距精細誤差**。
2. **動作設計 (`Discrete(9)` + 三段式距離縮放)**：
   - 保留 9 個基本動作 (`±x, ±y, ±z, ±yaw, hold`)，依離目標距離自動縮放速度：遠距 (`>=1.2 m`) `0.80 m/s` 快速過柱、中距 `0.40 m/s` 煞車、終點區 (`<0.4 m`) 縮為水平 `0.20 m/s`、垂直 `0.25 m/s` 與偏航 `0.36 rad/s` (`wz *= 0.60`，確保大於擾動上限 `0.15` 並消除大角度轉頭超時)。
3. **關鍵避坑經驗 (`v1 ~ v8` 消融結論)**：
   - **`v1` (柱前前後搖晃)**：橫移繞柱初期沒有縮短距離，需加入橫向推開柱子獎勵 (`+12`) 並對柱前按後退扣分 (`-0.30`)。
   - **`v2` (無障礙轉有障礙失敗)**：先在空場練到 `90%` 再放柱子，網路會沿用直線衝刺習慣直接撞柱 (`80%` 撞毀)，直接從頭在 3 柱世界訓練反而穩定。
   - **`v4` (過度避障封死通道)**：兩排柱子正中間最大淨距只有 `0.52 m`，在 `<0.65 m` 重罰會封死通道誘發逃逸出界。
   - **`v3 -> v8` (單變因收斂)**：維持 25 維 `v3` 底盤與 `300k` Replay Buffer 平滑續訓 (`250k -> 400k`)，僅保留終點區 `wz *= 0.60`，雙種子成功率從 `70.0%` 提升至 `82.5%`，碰撞率由 `19.5%` 降至 `11.5%`。

---

## 執行環境與重現指令

### 1. 環境版本
- **系統 / 模擬器**：Ubuntu 22.04 Docker (`nsysu_drone_vnc:iron`)、ROS 2 **Iron**、Gazebo Classic
- **Python**：`3.10.12`
- **主要套件版本**：
  ```text
  gymnasium==1.4.0
  matplotlib==3.10.9
  numpy==1.26.4
  torch==2.14.1
  stable-baselines3==2.9.2
  ```

### 2. 執行 100 回合確定性評測
先於終端機 1 啟動無頭 Gazebo 世界：
```bash
ros2 launch nsysu_drone_bringup nsysu_drone_gazebo.launch.py \
  use_gui:=false \
  world:=/path/to/RL_Final_Project/part2/worlds/task_e.world
```
再於終端機 2 執行評測 (可自行更換 `--seed`)：
```bash
cd /path/to/RL_Final_Project/part2
python3 test.py --model models/best_model.zip --episodes 100 --seed 42
```

### 3. 重現訓練 (`250k` 初訓 + `150k` 帶 Buffer 續訓 = `400k`)
```bash
cd /path/to/RL_Final_Project/part2

# Stage 1: 從頭訓練 250k 步
python3 train.py --total-timesteps 250000 --lr 3e-4 --init-eps 1.0 --final-eps 0.05 \
  --exploration-fraction 0.5 --stage v8_scratch_250k --seed 42 --device cuda

# Stage 2: 載入 250k Checkpoint 與 Replay Buffer 續訓至 400k 步
python3 train.py --resume models/checkpoints/d3qn_task_e_250000_steps.zip \
  --resume-buffer models/checkpoints/d3qn_task_e_replay_buffer_250000_steps.pkl \
  --total-timesteps 150000 --lr 1e-4 --init-eps 0.05 --final-eps 0.01 \
  --exploration-fraction 0.6 --stage v8_resume_400k --seed 42 --device cuda
```

---

## 使用提醒

本倉庫內容僅供學習交流、討論 RL 實作思路與報告撰寫參考，請勿直接抄襲程式碼或報告內容。
