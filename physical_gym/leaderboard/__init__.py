# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Scoring, statistics and tables of the leaderboard.

    python -m physical_gym.leaderboard.recompute        # from the score of every episode to every table, without training

``protocol``   the rules, with a hash that every result carries
``evaluate``   plays policies on given instances and counts violations
``stats``      means, paired differences and their intervals
``summary``    one JSON file with every number; ``tables`` writes it as Markdown in English and Chinese
``sealed``, ``opponents``, ``design``     what was fixed before the evaluation set was opened

The code that trains and chooses the settings is in folder ``reproduce/`` of the repository. It is not installed with the package.
"""
