"""Calculate features from sensor readings based on the physics of the machine."""

import math

import pandas as pd

DERIVED = ["power_w", "temp_diff_k", "stress"]


def add(x: pd.DataFrame) -> pd.DataFrame:
    return x.assign(
        # Mechanical power = torque x angular velocity (rad/s).
        power_w=x["torque_nm"] * x["rpm"] * 2 * math.pi / 60,
        # A smaller difference means poorer heat dissipation.
        temp_diff_k=x["process_temp_k"] - x["air_temp_k"],
        # A worn tool can withstand less torque.
        stress=x["torque_nm"] * x["tool_wear_min"],
    )
