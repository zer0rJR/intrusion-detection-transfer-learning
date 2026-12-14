"""SMOKE TEST ONLY: writes 8 small fake parquet files with dhoogla/cicids2017 names and columns so
the pipeline can be checked end to end without the real dataset. Its numbers mean nothing."""
import os
import sys

import numpy as np
import pandas as pd

COLS = ["Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Fwd Packets Length Total", "Bwd Packets Length Total", "Fwd Packet Length Max",
        "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Flow Bytes/s", "Flow Packets/s",
        "Flow IAT Mean", "Flow IAT Std", "Fwd IAT Mean", "Bwd IAT Mean", "Fwd PSH Flags",
        "Fwd Header Length", "Packet Length Mean", "Packet Length Std", "SYN Flag Count",
        "ACK Flag Count", "Init Fwd Win Bytes", "Init Bwd Win Bytes", "Down/Up Ratio",
        "Avg Packet Size", "Fwd Seg Size Min", "Active Mean", "Idle Mean"]
FILES = {  # name: (benign rows, attack label, attack rows, shift)
    "Benign-Monday-no-metadata.parquet": (8000, None, 0, 0),
    "Botnet-Friday-no-metadata.parquet": (3000, "Bot", 300, 1.5),
    "Bruteforce-Tuesday-no-metadata.parquet": (4000, "FTP-Patator", 600, 1.5),
    "DDoS-Friday-no-metadata.parquet": (3000, "DDoS", 1500, 2.5),
    "DoS-Wednesday-no-metadata.parquet": (4000, "DoS Hulk", 1500, 2.0),
    "Infiltration-Thursday-no-metadata.parquet": (6000, "Infiltration", 20, 1.0),
    "Portscan-Friday-no-metadata.parquet": (3000, "PortScan", 1000, 2.0),
    "WebAttacks-Thursday-no-metadata.parquet": (6000, "Web Attack � Brute Force", 150, 1.2),
}

out = sys.argv[1] if len(sys.argv) > 1 else "fake_data"
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
for name, (nb, lab, na, shift) in FILES.items():
    parts = [pd.DataFrame(rng.lognormal(3, 1.5, (nb, len(COLS))), columns=COLS).assign(Label="Benign")]
    if na:
        a = rng.lognormal(3, 1.5, (na, len(COLS)))
        a[:, rng.choice(len(COLS), 8, replace=False)] *= np.exp(shift)
        parts.append(pd.DataFrame(a, columns=COLS).assign(Label=lab))
    df = pd.concat(parts, ignore_index=True)
    df["Fwd PSH Flags"] = 0.0                                        # zero-variance (dropped)
    df["Avg Packet Size"] = df["Fwd Packet Length Mean"] * 1.01      # correlated (dropped)
    df.loc[df.sample(frac=0.001, random_state=1).index, "Flow Bytes/s"] = np.inf
    df.astype({c: "float32" for c in COLS}).to_parquet(os.path.join(out, name), index=False)
    print(name, len(df))
