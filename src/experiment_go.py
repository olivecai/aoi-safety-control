'''
This file is kind of like your typical 'const.py' in that it contains the parameters and settings for you
to edit to make variables AOI-dep or constant, for you to run with/out CBF, switching, lossless, etc.

When you are done editing here, then in terminal run 'main.py', which reads variables from this file directly.
'''

### you can edit the safe set parameters:
SAFE_SET_RADIUS=4.0
SAFE_SET_CENTER= 0 
SAFE_SET_EPSILON = 1e-2 
SAFE_TOLERANCE = 1e-10

# these are trajectory parameters
HUMAN_DESIRED_TRAJ_RADIUS = 4.0 #if exceeds SAFE_SET_RADIUS then you should see that clamping of trajecotry
N_s = 1200 #timesteps in ms
RNG_SEED = 1 # arbitrary random number
AOI_THRESHOLD = 13 #threshold for when to activate safe mode in the safe mode switching case (paper says 16 but my simualtions show 13-16 is all pretty much the same goodness)

### DO NOT EDIT THIS SECTION ####
# the cbf modes are enumerated so we can refer to them better. dont change this encoding
USE_NO_CBF=0
USE_STANDARD_CBF=1
USE_AOI_CBF=2
USE_AOI_VEL_CBF=3
USE_AOI_POS_CBF=4
USE_SLEW_U_CBF=5
USE_LOCAL_LIMIT=6
USE_LOCAL_LIMIT_WITH_VELOCITY_SLACK=7
USE_CLF_CBF = 8
USE_CLF_CBF_LOCAL_LIMIT=9
# and the binary modes are toggled using the bitwise XOR, ^1 
LOSSLESS = 1 # 1 := perfect ideal, 0:=delay+losing packets, etc
SWITCHING = 1 # 1:=when aoi threshold reaached switch to safe mode, 0:=never use the safe mode
AOI_AWARE=1 # 1:=current_aoi is recorded as the actual aoi, 0:=even if the current aoi is dynamic, always record current_aoi as 1 (this simulate aoi IGNORANT case)
#########################


### edit these for your simulation run, where in the main.py loop it will go through each of the unique cases ###
SWITCHING_SIMULATION =[SWITCHING^1]
CBF_SIMULATION = [USE_CLF_CBF_LOCAL_LIMIT]
LOSSLESS_SIMULATION=[LOSSLESS^1]
AOI_SIMULATION=[AOI_AWARE]
RANDOM_SEEDS = [RNG_SEED+i for i in range(100)] # you can add more random seeds to this list to run multiple runs of the same simulation with different random seeds, and then take the mean and variance of the results


HIST_SIMULATION = [(1, 1)]      # list of (n_x, n_u) history lengths, e.g. [(0, 0), (1, 1), (3, 3)]
CLF_SIMULATION = ["velocity"]  # None = no CLF; "velocity" = velocity -> 0;
                                                 # "tracking" = position error w.r.t. last received reference
ALPHA = .05                   # CLF decay per step (must NOT depend on AoI)
SLACK_WEIGHT = 1.0             # CLF slack penalty (must NOT depend on AoI)
NO_CBF_VALUES = (None, False, 0, "none", "None")   # cbf_mode values meaning "no filter"

# Crash-reference scenario
HUMAN_TRAJECTORY = "straight"  # "straight", "skinny_ellipse", "circle", or "spiral"
STRAIGHT_EXIT = HUMAN_TRAJECTORY == "straight"
STRAIGHT_EXIT_DIRECTION = (1.0, 0.0)
STRAIGHT_EXIT_START_RADIUS = 0.50 * SAFE_SET_RADIUS
STRAIGHT_EXIT_END_RADIUS = 1.50 * SAFE_SET_RADIUS

SKINNY_ELLIPSE_MAJOR_RADIUS = 1.50 * SAFE_SET_RADIUS
SKINNY_ELLIPSE_MINOR_RADIUS = 0.15

FORCE_FORWARD_OUTAGE = True
FORWARD_OUTAGE_START = 300
FORWARD_OUTAGE_END = 700

CIRCLE_ENTRANCE_TURNS = 0.25
CIRCLE_TURNS = 1.0

