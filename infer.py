import os, argparse, sys
from pathlib import Path
from glob import glob
import numpy as np
from PIL import Image
import matplotlib as mpl
import torch
from fourierModule import FNO2d

parser = argparse.ArgumentParser(description="Process required arguments")
parser.add_argument("-m", "--model", type=Path, required=True, help="Path to converged model")
parser.add_argument("-d", "--dir", type=Path, required=True, help="Test directory")
args = parser.parse_args()

checkpointFile = args.model
dir = args.dir

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
print("Using device:", device)

state_dict = torch.load(checkpointFile, map_location=device, weights_only=True)

# Recreate the model with the same hyperparameters used when training; predict all 50 steps at once
modes = state_dict["conv_layers.0.weights1"].shape[2]   # 24
width = state_dict["lift.bias"].shape[0]                # 32
nsteps = state_dict["proj2.bias"].shape[0]              # 1 - the number of timesteps to infer
model = FNO2d(out_steps=nsteps, modes1=modes, modes2=modes, width=width).to(device) # num_layers=4
model.load_state_dict(state_dict)   # load the saved weights (map_location handles CPU/GPU differences safely)

initialConditions = sorted(glob(os.path.join(dir, "r*s0000.png")))
runs = [os.path.basename(ic)[1:5] for ic in initialConditions]

cmap = mpl.colormaps["viridis"]

model.eval()   # put nn.Module into evaluation/inference mode
for run in runs:
    testImageFile = os.path.join(dir, f"r{run}s0000.png")
    testImage = np.asarray(Image.open(testImageFile).convert("L"), dtype=np.float32) / 255.0
    testTensor = torch.from_numpy(testImage).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, nx, ny)
    with torch.no_grad():
        predictedSteps = model(testTensor).squeeze(0).cpu().numpy()
    print("Predicted output shape:", predictedSteps.shape)  # (51, 500, 500)
    # ---
    # save initial + all predicted frames
    # for idx, step in enumerate(predictedSteps, start=1):
    #     frame = np.clip(step * 255.0, 0, 255).astype(np.uint8)
    #     rgb = (cmap(frame / 255.0)[..., :3] * 255).astype(np.uint8)
    #     Image.fromarray(rgb, mode="RGB").save(os.path.join(dir, f"pred{run}f{idx:02d}.png"))
    # ---
    # save the last predicted frame
    idx = nsteps - 1
    frame = np.clip(predictedSteps[idx] * 255.0, 0, 255).astype(np.uint8)
    rgb = (cmap(frame / 255.0)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(os.path.join(dir, f"pred{run}.png"))
