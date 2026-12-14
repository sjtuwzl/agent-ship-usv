# -*- coding: utf-8 -*-
"""ship_code 全局统一配置（100% 自包含，不引用项目目录外的任何文件）。"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS = DATA_DIR          # 兼容 downstream 标定档案加载路径（calib_*.json, tuned_controller.json）
OUTPUTS_DIR = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
CACHE_DIR = os.path.join(LOGS, "cache")

for _d in (DATA_DIR, OUTPUTS_DIR, LOGS, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)


def _load_local_dotenv():
    """读取本地 ship_code/.env（若存在），不覆盖已设置的环境变量。"""
    env_file = os.path.join(ROOT, ".env")
    if not os.path.isfile(env_file):
        return
    with open(env_file, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_local_dotenv()

# ==================== 2D 仿真核心常数 ====================
T_SIM = 120.0
DECIDE_EVERY = 2.5
SCENARIOS = ("straight", "greedy", "cross")
FIDELITIES = ("B1", "B2", "B3")
EXECUTORS = ("ideal", "pid_bare", "pid_aw_lpf", "otter")

SIM = dict(
    dt=0.05,
    duration=T_SIM,
    decide_every=DECIDE_EVERY,
    stale_s=10.0,
    n_usv=3,
    usv_v_max=4.0,
    usv_a_max=0.6,
    usv_w_max=0.9,
    world=(0.0, 150.0, 0.0, 150.0),
    perception_r=50.0,
    capture_r=15.0,
    capture_sectors=4,
    capture_need=3,
    capture_hold=3.0,
    safety_dist=5.0,
    sep=True,
    sep_dist=6.0,
    sep_gain=1.0,
    min_sep=2.0,
    target_min_sep=2.0,
    target_safe_dist=3.8,
    target_guard_dist=9.5,
    sep_tangential=0.6,
    damp_near_target=True,
    arch="center",
    goal_r=7.0,
)

# B3 通信与感知缺陷默认参数
B3_DELAY = float(os.environ.get("DA_B3_DELAY", 1.0))
B3_LOSS = float(os.environ.get("DA_B3_LOSS", 0.20))
B3_SENSOR = float(os.environ.get("DA_B3_SENSOR", 1.0))

# ==================== 谓词白名单与等级分位数 ====================
PREDICATE_CATALOG = {
    "capture_time": {
        "better": "min",
        "unit": "s",
        "desc": "围捕完成时间（未捕获记 T_SIM=120s）",
        "requires_confirmation": False,
    },
    "min_pair_dist": {
        "better": "max",
        "unit": "m",
        "desc": "全程艇间最小距离",
        "requires_confirmation": False,
    },
    "sector_gap": {
        "better": "min",
        "unit": "deg",
        "desc": "围捕阶段三艇相对目标的最大相邻角间隙（越小越铺开，理想120度）",
        "requires_confirmation": False,
    },
    "path_length": {
        "better": "min",
        "unit": "m",
        "desc": "三艇全程累计总航程（能耗代理）",
        "requires_confirmation": False,
    },
    "collision_steps": {
        "better": "min",
        "unit": "steps",
        "desc": "两艇间距或艇与目标船间距低于船体最小间距(2.0m)的步数（碰撞硬指标）",
        "requires_confirmation": False,
    },
    "thrust_peak": {
        "better": "min",
        "unit": "deg",
        "desc": "等效舵角/差动推力指令峰值（代理指标，用前需确认）",
        "requires_confirmation": True,
    },
    "turn_time": {
        "better": "min",
        "unit": "s",
        "desc": "大角度转向（>=45度）完成收敛到5度内的平均时间",
        "requires_confirmation": False,
    },
}

DEFAULT_SCALES = {
    "capture_time": 120.0,
    "min_pair_dist": 10.0,
    "sector_gap": 240.0,
    "path_length": 600.0,
    "collision_steps": 20.0,
    "thrust_peak": 30.0,
    "turn_time": 10.0,
}

LEVEL_QUANTILES = {
    "high":   {"min": 0.20, "max": 0.80},
    "medium": {"min": 0.50, "max": 0.50},
    "low":    {"min": 0.80, "max": 0.20},
}

# ==================== LLM 配置 ====================
BASE_URL = os.environ.get("DS_BASE", "https://api.deepseek.com")
MODEL = os.environ.get("DS_MODEL", "deepseek-chat")
TEMPERATURE = 0.0
MAX_TOKENS = 2048
REQUEST_TIMEOUT = (10, 120)
MAX_RETRIES = 3


def get_api_key(explicit=None):
    key = explicit or os.environ.get("DEEPSEEK_API_KEY")
    if key and not key.startswith("TODO"):
        return key
    raise RuntimeError("未找到 DEEPSEEK_API_KEY，请在环境变量或 ship_code/.env 中配置")


def calibration_path(fidelity="B2", executor="ideal"):
    """返回本地 data/ 下的官方标定档案路径。"""
    fname = f"calib_{fidelity}_{executor}.json"
    path = os.path.join(DATA_DIR, fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少标定档案：{path}")
    return path
