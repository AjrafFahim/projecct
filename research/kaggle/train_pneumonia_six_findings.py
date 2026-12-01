# Kaggle code cell: fresh six-finding training including Pneumonia.
# Attach this private code dataset and NIH ChestX-ray14 as notebook inputs.
from pathlib import Path
import sys
import zipfile
import yaml
import torch

INPUT_ROOT = Path("/kaggle/input")
CODE_DATASET = INPUT_ROOT / "datasets/ajraffahim/pulmoai-research-code-pneumonia"
EXTRACT_ROOT = Path("/kaggle/working/pulmoai_research_source")
EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)

# The uploaded Kaggle dataset may expose the project as a ZIP or as folders.
for archive_path in CODE_DATASET.rglob("pulmoai_research_bundle_pneumonia.zip"):
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(EXTRACT_ROOT)

search_roots = [CODE_DATASET, EXTRACT_ROOT]
package_dirs = [
    file_path.parent
    for root in search_roots
    if root.exists()
    for file_path in root.rglob("data.py")
    if file_path.parent.name == "pulmoai_research"
]
if not package_dirs:
    raise FileNotFoundError(
        "Updated PulmoAI package not found. Attach the new code dataset containing "
        "pulmoai_research_bundle_pneumonia.zip."
    )
package_src = package_dirs[0].parent
sys.path.insert(0, str(package_src))

from pulmoai_research.data import FINDINGS
from pulmoai_research.train import smoke_test, train

DATA_ROOT = INPUT_ROOT / "datasets/nih-chest-xrays/data"
if not (DATA_ROOT / "Data_Entry_2017.csv").is_file():
    matches = list(INPUT_ROOT.rglob("Data_Entry_2017.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one NIH metadata CSV; found: {matches[:5]}")
    DATA_ROOT = matches[0].parent
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator before training.")

# Package is in research/src; configs are alongside src under research/configs.
research_root = package_src.parent
config_path = research_root / "configs" / "nih_chestxray14.yaml"
if not config_path.is_file():
    raise FileNotFoundError(f"Training config not found: {config_path}")
config = yaml.safe_load(config_path.read_text())
config["data_root"] = str(DATA_ROOT)
config["output_dir"] = "/kaggle/working/pulmoai/densenet121_pneumonia6"
config["pretrained"] = True
config["verify_all_images"] = False
if tuple(config["findings"]) != tuple(FINDINGS):
    raise ValueError(f"Label mismatch: config={config['findings']}, code={FINDINGS}")

runtime_config = Path("/kaggle/working/nih_chestxray14_pneumonia_runtime.yaml")
runtime_config.write_text(yaml.safe_dump(config, sort_keys=False))
print("Training labels:", FINDINGS)
print("Starting fresh six-output training; do not pass the old five-output checkpoint.")
smoke_test(runtime_config, batch_size=2)
selected_checkpoint = train(runtime_config)
print("Selected checkpoint:", selected_checkpoint)
