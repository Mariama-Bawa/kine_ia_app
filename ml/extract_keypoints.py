import csv
from pathlib import Path
import numpy as np
import pickle

SELECTED_EXERCISES = {
    "ex1": 0,
    "ex2": 1,
    "ex3": 2,
}

CTS_THRESHOLD = 0.85


def angle_3pts(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos_val = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def to_2d_sequence(cell):
    """Convertit un tableau (T, 7) ou (T, >=2) en séquence (T, 2) de coordonnées (x, y)."""
    arr = np.array(cell, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2]
    if arr.ndim == 1 and arr.size % 7 == 0:
        return arr.reshape(-1, 7)[:, :2]
    return np.empty((0, 2), dtype=np.float32)


def run_extraction(
    pkl_path="data/kimore/kimore_exercise_dataset.pkl",
    output_csv="data/processed_angles.csv",
    step=3,
):
    with open(pkl_path, "rb") as f:
        dataset = pickle.load(f)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "exercise_id",
        "l_shoulder_angle",
        "r_shoulder_angle",
        "l_elbow_angle",
        "r_elbow_angle",
        "l_hip_angle",
        "r_hip_angle",
        "shoulder_y_diff_norm",
        "mean_conf",
        "cts",
        "label",
    ]

    rows_written = 0

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for ex_key, exo_id in SELECTED_EXERCISES.items():
            if ex_key not in dataset:
                print(f"Clé {ex_key} absente, ignorée.")
                continue

            df = dataset[ex_key]
            for _, row in df.iterrows():
                cts_val = float(row.get("cTS", 0.0))
                if np.isnan(cts_val):
                    continue
                label_val = 1 if cts_val >= CTS_THRESHOLD else 0

                joints = {
                    "l_sh": to_2d_sequence(row["shoulderleft"]),
                    "r_sh": to_2d_sequence(row["shoulderright"]),
                    "l_el": to_2d_sequence(row["elbowleft"]),
                    "r_el": to_2d_sequence(row["elbowright"]),
                    "l_wr": to_2d_sequence(row["wristleft"]),
                    "r_wr": to_2d_sequence(row["wristright"]),
                    "l_hip": to_2d_sequence(row["hipleft"]),
                    "r_hip": to_2d_sequence(row["hipright"]),
                    "l_knee": to_2d_sequence(row["kneeleft"]),
                    "r_knee": to_2d_sequence(row["kneeright"]),
                }

                min_len = min(len(v) for v in joints.values())
                if min_len == 0:
                    continue

                for t in range(0, min_len, step):
                    l_sh_ang = angle_3pts(joints["l_hip"][t], joints["l_sh"][t], joints["l_el"][t])
                    r_sh_ang = angle_3pts(joints["r_hip"][t], joints["r_sh"][t], joints["r_el"][t])
                    l_el_ang = angle_3pts(joints["l_sh"][t], joints["l_el"][t], joints["l_wr"][t])
                    r_el_ang = angle_3pts(joints["r_sh"][t], joints["r_el"][t], joints["r_wr"][t])
                    l_hip_ang = angle_3pts(joints["l_sh"][t], joints["l_hip"][t], joints["l_knee"][t])
                    r_hip_ang = angle_3pts(joints["r_sh"][t], joints["r_hip"][t], joints["r_knee"][t])

                    torso_h = max(
                        float(np.linalg.norm(joints["l_sh"][t] - joints["l_hip"][t])),
                        float(np.linalg.norm(joints["r_sh"][t] - joints["r_hip"][t])),
                        1e-4,
                    )
                    shoulder_y_diff_norm = float(
                        abs(joints["l_sh"][t][1] - joints["r_sh"][t][1]) / torso_h
                    )

                    feats = [
                        l_sh_ang,
                        r_sh_ang,
                        l_el_ang,
                        r_el_ang,
                        l_hip_ang,
                        r_hip_ang,
                        shoulder_y_diff_norm,
                        1.0,
                    ]
                    if any(np.isnan(x) or np.isinf(x) for x in feats):
                        continue

                    writer.writerow([exo_id, *feats, round(cts_val, 4), label_val])
                    rows_written += 1

    print(f"Extraction terminée : {rows_written} lignes enregistrées dans {out_path}")


if __name__ == "__main__":
    run_extraction()