"""M7 step 4d: idle-clip boxes with each model's cut matched by recall, so stock isn't flattered by a fixed 0.5
(at 0.5 stock finds 24% of the checked test's people, the students 70-75%).

    uv run python dev/research/m7_students/matched.py

For 50 / 70 / 80% recall on the 312 checked frames (a person found: a box at IoU >= 0.5, greedy by score), the
score cut each 500-frame seed-0 student and stock@640 needs, and their boxes above it on the idle clips. Raw counts:
the person judged only the students' boxes at 0.5 (idle_check.py).
"""
import json, sys
