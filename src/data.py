import numpy as np

RGB_CLASSES = ["aircraft", "GSE", "person", "FOD"]
LIDAR_CLASSES = ["aircraft", "GSE", "person", "background"]

def generate_rgb_dataset(n, img_size=224, num_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    imgs = rng.integers(0, 255, (n, img_size, img_size, 3), dtype=np.uint8)
    labels = rng.uniform(0, 1, (n, num_classes)).astype(np.float32)
    boxes = rng.uniform(0, 1, (n, num_classes, 4)).astype(np.float32)
    return imgs, labels, boxes

def generate_lidar_dataset(n, n_points=1024, num_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    clouds = rng.normal(0, 5, (n, n_points, 4)).astype(np.float32)
    labels = rng.integers(0, num_classes, (n, n_points)).astype(np.int64)
    return clouds, labels

def generate_thermal_dataset(n, img_size=128, seed=0):
    rng = np.random.default_rng(seed)
    imgs = rng.integers(0, 255, (n, img_size, img_size), dtype=np.uint8)
    labels = rng.integers(0, 2, n).astype(np.int64)
    return imgs, labels

def generate_turnaround_dataset(n, seq_len=10, n_milestones=8, n_static=5, seed=0):
    rng = np.random.default_rng(seed)
    seq = rng.uniform(0, 1, (n, seq_len, 3)).astype(np.float32)
    seq[:, :, 0] = rng.integers(0, n_milestones, (n, seq_len))
    static = rng.uniform(0, 1, (n, n_static)).astype(np.float32)
    delay = rng.normal(10, 5, n).astype(np.float32)
    return seq, static, delay
