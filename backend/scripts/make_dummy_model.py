"""Create a RANDOM-WEIGHT checkpoint so you can test the API locally before your real model is ready.
   python scripts/make_dummy_model.py [arch]      (writes models/best_model.pth)
   Predictions from this file are meaningless - replace it with Notebook 04's deployment_model/best_model.pth."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.tea_models import build_model

names = ["Tea Algal leaf Spot", "Helopeltis", "Healthy", "Gray Blight", "Caterpillar", "Brown Blight"]
arch = sys.argv[1] if len(sys.argv) > 1 else "efficientnet_b0"
m = build_model(arch, len(names), pretrained=False)
out = Path(__file__).resolve().parent.parent / "models"; out.mkdir(exist_ok=True)
torch.save(dict(arch=arch, tag=arch + "_DUMMY", state_dict=m.state_dict(), class_names=names), out / "best_model.pth")
json.dump(names, open(out / "class_names.json", "w"))
print("wrote", out / "best_model.pth")
