import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

KP = {
    "l_shoulder": 5, "r_shoulder": 6,
    "l_elbow": 7,    "r_elbow": 8,
    "l_wrist": 9,    "r_wrist": 10,
    "l_hip": 11,     "r_hip": 12,
    "l_knee": 13,    "r_knee": 14,
}

EXERCISE_MAP = {
    "arm_elevation": 0,   # KIMORE ex1 : Élévation des bras
    "lateral_tilt": 1,    # KIMORE ex2 : Inclinaison latérale du tronc bras tendus
    "trunk_rotation": 2,  # KIMORE ex3 : Rotation du tronc
}


def angle_3pts(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos_val = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


class KinePoseAnalyzer:
    def __init__(
        self,
        yolo_path="models/yolov8n-pose.pt",
        tf_model_path="models/kine_classifier.keras",
        scaler_path="models/scaler.json",
    ):
        self.yolo = YOLO(yolo_path)
        self.tf_model = None
        self.mean = None
        self.std = None

        if Path(tf_model_path).exists() and Path(scaler_path).exists():
            self.tf_model = tf.keras.models.load_model(tf_model_path)
            with open(scaler_path, "r", encoding="utf-8") as f:
                scaler = json.load(f)
            self.mean = np.array(scaler["mean"], dtype=np.float32)
            self.std = np.array(scaler["std"], dtype=np.float32)

    def analyze_frame(self, frame_bgr, exercise_id: str):
        results = self.yolo(frame_bgr, verbose=False)[0]
        annotated = results.plot()

        if results.keypoints is None or len(results.keypoints.xy) == 0:
            return annotated, {
                "detected": False,
                "score": 0.0,
                "feedback": "Aucune personne détectée : reculez légèrement ou améliorez l'éclairage.",
                "reasons": ["Squelette non détecté par la caméra"],
                "positives": [],
            }

        pts = results.keypoints.xy[0].cpu().numpy()
        confs = (
            results.keypoints.conf[0].cpu().numpy()
            if results.keypoints.conf is not None
            else np.ones(pts.shape[0], dtype=np.float32)
        )

        if pts.shape[0] < 15:
            return annotated, {
                "detected": False,
                "score": 0.0,
                "feedback": "Points clés incomplets : assurez-vous que votre buste, vos bras et vos hanches sont visibles.",
                "reasons": ["Articulations incomplètes dans le cadre"],
                "positives": [],
            }

        l_sh = angle_3pts(pts[KP["l_hip"]], pts[KP["l_shoulder"]], pts[KP["l_elbow"]])
        r_sh = angle_3pts(pts[KP["r_hip"]], pts[KP["r_shoulder"]], pts[KP["r_elbow"]])
        l_el = angle_3pts(pts[KP["l_shoulder"]], pts[KP["l_elbow"]], pts[KP["l_wrist"]])
        r_el = angle_3pts(pts[KP["r_shoulder"]], pts[KP["r_elbow"]], pts[KP["r_wrist"]])
        l_hip = angle_3pts(pts[KP["l_shoulder"]], pts[KP["l_hip"]], pts[KP["l_knee"]])
        r_hip = angle_3pts(pts[KP["r_shoulder"]], pts[KP["r_hip"]], pts[KP["r_knee"]])

        shoulder_w = max(float(np.linalg.norm(pts[KP["l_shoulder"]] - pts[KP["r_shoulder"]])), 1e-4)
        torso_h = max(
            float(np.linalg.norm(pts[KP["l_shoulder"]] - pts[KP["l_hip"]])),
            float(np.linalg.norm(pts[KP["r_shoulder"]] - pts[KP["r_hip"]])),
            1e-4,
        )

        shoulder_y_diff_norm = float(abs(pts[KP["l_shoulder"]][1] - pts[KP["r_shoulder"]][1]) / torso_h)
        rotation_ratio = float(shoulder_w / torso_h)
        mean_conf = float(np.mean(confs[5:15]))

        exo_num = EXERCISE_MAP.get(exercise_id, 0)
        feat_vec = np.array(
            [[exo_num, l_sh, r_sh, l_el, r_el, l_hip, r_hip, shoulder_y_diff_norm, mean_conf]],
            dtype=np.float32,
        )

        tf_prob = 0.75
        if self.tf_model is not None and self.mean is not None and self.std is not None:
            norm_vec = (feat_vec - self.mean) / self.std
            tf_prob = float(self.tf_model.predict(norm_vec, verbose=0)[0][0])

        reasons = []
        positives = []
        penalties = 0.0

        if mean_conf < 0.55:
            reasons.append("Visibilité des articulations faible (confiance YOLO basse)")
            penalties += 15.0

        if exercise_id == "arm_elevation":
            avg_sh = (l_sh + r_sh) / 2.0
            if avg_sh < 70.0:
                reasons.append(f"Élévation des bras insuffisante (angle moyen {avg_sh:.0f}°, cible >= 80°)")
                penalties += 25.0
            else:
                positives.append(f"Bonne amplitude d'élévation des bras ({avg_sh:.0f}°)")

            if shoulder_y_diff_norm > 0.14:
                reasons.append("Épaules déséquilibrées ou inclinaison latérale du tronc")
                penalties += 20.0
            else:
                positives.append("Épaules bien alignées sans compensation latérale")

        elif exercise_id == "lateral_tilt":
            avg_el = (l_el + r_el) / 2.0
            if avg_el < 145.0:
                reasons.append(f"Bras trop pliés (angle coude moyen {avg_el:.0f}°, gardez les bras tendus)")
                penalties += 20.0
            else:
                positives.append("Bras bien tendus pendant le mouvement")

            if shoulder_y_diff_norm < 0.04:
                reasons.append("Inclinaison latérale du tronc trop faible ou absente")
                penalties += 25.0
            elif shoulder_y_diff_norm > 0.45:
                reasons.append("Inclinaison latérale excessive : gardez le contrôle du tronc")
                penalties += 20.0
            else:
                positives.append("Inclinaison latérale du tronc contrôlée")

        elif exercise_id == "trunk_rotation":
            if shoulder_y_diff_norm > 0.18:
                reasons.append("Inclinaison latérale parasite : tournez le tronc sans pencher sur le côté")
                penalties += 20.0
            else:
                positives.append("Ligne des épaules stable sans inclinaison latérale")

            if rotation_ratio > 0.95:
                reasons.append("Rotation du tronc encore faible : pivotez davantage le buste")
                penalties += 20.0
            else:
                positives.append("Rotation du buste visible et engagée")

        biomech_score = max(0.0, min(100.0, 100.0 - penalties))
        final_score = round(0.5 * (tf_prob * 100.0) + 0.5 * biomech_score, 1)

        if not reasons:
            feedback = f"Mouvement conforme (Score TF : {tf_prob*100:.0f}%). Gardez ce contrôle."
        else:
            feedback = "À ajuster : " + reasons[0]

        return annotated, {
            "detected": True,
            "score": final_score,
            "tf_probability": round(tf_prob * 100, 1),
            "feedback": feedback,
            "reasons": reasons,
            "positives": positives,
        }