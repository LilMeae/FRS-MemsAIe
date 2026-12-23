"""Field geometry (metres, x along the field, z across), match schedule and action layout."""
HALF_X, HALF_Z = 8.270494, 4.034663
HUB_X, HUB_HALF, ZONE_DEPTH = 3.6449, 0.5969, 4.0287
PHASES = ["auto", "gap", "transition", "shift1", "shift2", "shift3", "shift4", "endgame"]
PHASE_ID = {n: i for i, n in enumerate(PHASES)}
# drive_forward, drive_right, turn_right in [-1, 1], then on/off buttons
N_AXES, BUTTONS = 3, ("intake", "score", "outtake", "climb", "special", "still", "stow")
ACT_DIM = N_AXES + len(BUTTONS)
STILL = N_AXES + BUTTONS.index("still")               # lets go of all three axes, so that a robot can stand still
STOW = N_AXES + BUTTONS.index("stow")                 # the game's "Intake in" key
RARELY = -5.5                                         # a new button's starting point: tried in 1 of 250 decisions
