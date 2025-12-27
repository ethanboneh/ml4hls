"""
Minimal PyTorch -> hls4ml -> HLS example

Requirements:
  pip install torch hls4ml numpy
  Vivado/Vitis HLS (optional, only for synthesis)
"""

import torch
import torch.nn as nn
import numpy as np
import hls4ml

# -----------------------------
# 1. Define PyTorch model
# -----------------------------

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = TinyNet()
model.eval()

# -----------------------------
# 2. Create hls4ml config from PyTorch model
# -----------------------------

# Define input shape as tuple (batch dimension excluded)
input_shape = (32,)

# Generate default config
config = hls4ml.utils.config_from_pytorch_model(
    model,
    input_shape,
    granularity="name"
)

# Global HLS settings
config["Model"]["Precision"] = "ap_fixed<16,6>"
config["Model"]["ReuseFactor"] = 1

print("HLS Config:")
print(config)

# -----------------------------
# 3. Convert PyTorch -> hls4ml
# -----------------------------

hls_model = hls4ml.converters.convert_from_pytorch_model(
    model,
    input_shape=input_shape,
    hls_config=config,
    output_dir="hls_project",
    part="xcvu9p-flga2104-2L-e",  # CHANGE FPGA
    clock_period=5.0
)

# -----------------------------
# 4. Write HLS project files
# -----------------------------

hls_model.write()

# -----------------------------
# 5. Print the generated HLS code
# -----------------------------

import os

hls_dir = "hls_project/firmware"

print("\n" + "="*60)
print("GENERATED HLS FILES")
print("="*60)

# Print main project header
header_file = os.path.join(hls_dir, "myproject.h")
if os.path.exists(header_file):
    print(f"\n--- {header_file} ---\n")
    with open(header_file) as f:
        print(f.read())

# Print main project source
cpp_file = os.path.join(hls_dir, "myproject.cpp")
if os.path.exists(cpp_file):
    print(f"\n--- {cpp_file} ---\n")
    with open(cpp_file) as f:
        print(f.read())

print("\n" + "="*60)
print(f"Full HLS project written to: hls_project/")
print("="*60)
