"""Instructions + optional download for real datasets.

Real data is only *required* for production training; the demo runs on synthetic
data out of the box. Uncomment / run the relevant block when ready.
"""
import os
import subprocess
import sys


def airport_vehicle_dataset():
    """Kaggle AirportVehicleDataset RGB detection with bboxes.

    Prereq: `pip install kaggle` and ~/.kaggle/kaggle.json API token.
    Docs: https://www.kaggle.com/datasets/
    """
    os.makedirs("data/raw/airport_vehicle", exist_ok=True)
    subprocess.check_call([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", "aryashah2k/aircrafts-detection-dataset",   # replace with exact slug
        "-p", "data/raw/airport_vehicle", "--unzip"
    ])


def sirlab_synthetic():
    """SiRLab aviation LiDAR datasets from Hugging Face.

    Prereq: `pip install datasets`.
    """
    from datasets import load_dataset
    ds = load_dataset("sirlab/aviation-apron-lidar", split="train")
    print(f"Loaded {len(ds)} samples. To convert to local .npy format: iterate and save.")


def epfl_thermal():
    """EPFL APU thermography â€” request access via EPFL research page.

    Place downloaded frames in data/raw/epfl_thermal/{on,off}/.
    The synthetic generator already mimics this structure, so training works
    with either source.
    """
    print("Request access: https://www.epfl.ch/labs/... (APU thermography study)")
    print("Then place frames in data/raw/epfl_thermal/{on,off}/ and set "
          "cfg['apu']['real_data_dir'] in config.yaml.")


def transport_policy_turnaround():
    """Ground handling turnaround milestones from Transport Policy study.

    Typically available in the paper's supplementary material. Save as CSV:
    data/raw/turnaround/milestones.csv with columns:
    flight_id, milestone_id, duration_s, time_since_start_s,
    pax_count, baggage_count, airline_id, scheduled_tobt, actual_tobt
    """
    print("Download from paper supplementary and save to data/raw/turnaround/milestones.csv")


if __name__ == "__main__":
    print("Available dataset adapters:")
    print("  1) airport_vehicle_dataset  (Kaggle)")
    print("  2) sirlab_synthetic         (Hugging Face)")
    print("  3) epfl_thermal             (EPFL request)")
    print("  4) transport_policy_turnaround (paper supplementary)")
    print("\nSet the exact slug / access URLs in this file, then call the function.")
