from pathlib import Path
import torch

PROJECT_ROOT = Path("/mnt/FLAME/Sanjai's Documents/HEART PROJECT")
VIDEOS_DIR = PROJECT_ROOT / "EchoNet-Dynamic" / "Videos"
FILE_LIST_CSV = PROJECT_ROOT / "FileList.csv"
VOLUME_TRACINGS_CSV = PROJECT_ROOT / "VolumeTracings.csv"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 112
PAD_SIZE = 124
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
