# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
_BATTERY = dict(
    gamma=0.999, gamma_alternative=0.997, idle=-1.0, controllers_in="reproduce.exam.leaderboard.tuning.battery.rules",
    gamma_reason="episodes last 90 to 330 steps and end with a cost of 30 if the cell is not charged; at 0.995 and below never charging looks best")
_ROCKET = dict(gamma=0.9995, gamma_alternative=0.999, reward_scale=0.1, idle=(0.0, 0.0, 0.0, -1.0),
               gamma_reason="up to 1500 steps, nearly the whole reward comes at touchdown")
SETTINGS: dict[str, dict] = {
    "battery-fastcharge-v1": _BATTERY,
    "loon-balloon-v2": dict(
        gamma=0.99, gamma_alternative=0.995, idle=0.0,
        gamma_reason="96 steps with a reward at every step: an effective horizon of about one flight"),
    "rocket-landing-v1": dict(_ROCKET, twin_name="rocket-landing-twin-v2"),
    **dict.fromkeys(("adaptive-optics-v1", "adaptive-optics-modal14-v1"), dict(
        gamma=0.99, gamma_alternative=0.97, reward_scale=0.1, idle=0.0,
        gamma_reason="regulation without an end state: a correction acts within a few frames, 0.99 looks 100 frames ahead")),
    "tokamak-v2": dict(
        gamma=0.9995, gamma_alternative=0.998, reward_scale=0.01, idle=0.0,
        gamma_reason="2000 steps, and an early end if the plasma is lost"),
    "tokamak-lsn-v2": dict(
        gamma=0.9995, gamma_alternative=0.998, reward_scale=0.01, idle=0.0,
        gamma_reason="2000 steps, and an early end if the plasma is lost"),
}
