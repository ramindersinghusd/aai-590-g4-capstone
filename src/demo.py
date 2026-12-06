"""End-to-end demo: data -> training -> inference -> report. Run: python -m src.demo"""
import yaml
import numpy as np
import torch

from src.train import (train_rgb, train_lidar, train_apu, train_turnaround)
from src.data import (generate_rgb_dataset, generate_lidar_dataset,
                      generate_thermal_dataset, generate_turnaround_dataset)
from src.fusion import run_inference


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])

    print("STEP 1  -  training all four modules")
    r_rgb   = train_rgb(cfg)
    r_lidar = train_lidar(cfg)
    r_apu   = train_apu(cfg)
    r_gru   = train_turnaround(cfg)

    print("\nSTEP 2  -  running fusion inference on a simulated snapshot")
    rgb, _, _ = generate_rgb_dataset(1, cfg["rgb"]["img_size"], cfg["rgb"]["num_classes"], seed=999)
    lidar, _ = generate_lidar_dataset(1, cfg["lidar"]["n_points"], cfg["lidar"]["num_classes"], seed=999)
    thermal, _ = generate_thermal_dataset(1, cfg["apu"]["img_size"], seed=999)
    seq, static, _ = generate_turnaround_dataset(1, cfg["turnaround"]["seq_len"],
                                                  cfg["turnaround"]["n_milestones"],
                                                  cfg["turnaround"]["n_static"], seed=999)
    snap = {"rgb": rgb[0], "lidar": lidar[0], "thermal": thermal[0],
            "seq": seq[0], "static": static[0]}
    result = run_inference(cfg, snap)

    print("\nSTEP 3  -  result")
    print(f"  Ramp status       : {result['ramp']['status']}  (score {result['ramp']['score']})")
    print(f"  APU violation     : {result['apu']['violation']}  "
          f"(conf {result['apu']['confidence']:.3f})")
    print(f"  Collision alerts  : {len(result['collisions'])}")
    for c in result["collisions"]:
        print(f"    - {c}")
    print(f"  Expected delay    : {result['delay']['expected_delay_min']} min "
          f"({result['delay']['risk']})")
    print(f"  RGB presence      : {result['rgb_presence']}")

    print("\nSTEP 4  -  model metrics")
    print(f"  RGB          : {r_rgb}")
    print(f"  LiDAR        : {r_lidar}")
    print(f"  APU          : {r_apu}")
    print(f"  Turnaround   : {r_gru}")


if __name__ == "__main__":
    main()
