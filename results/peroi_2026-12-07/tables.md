
### Robot-present test windows, 8 s: ADE (m)

| Method | all | lone ped | 2+ peds | stationary | moving | avoid | neutral | attract |
|---|---|---|---|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| CV | 1.343 [1.269, 1.415] | 1.180 [1.044, 1.341] | 1.367 [1.284, 1.451] | 1.343 [1.269, 1.418] | 1.330 [0.865, 1.759] | 1.444 [1.325, 1.573] | 1.280 [1.193, 1.375] | 1.629 [1.221, 2.064] |
| SFM † | 1.102 [1.036, 1.176] | 1.005 [0.880, 1.166] | 1.117 [1.044, 1.200] | 1.105 [1.038, 1.181] | 1.028 [0.592, 1.678] | 1.053 [0.967, 1.146] | 1.110 [1.030, 1.205] | 1.329 [0.896, 1.867] |
| ORCA † | 1.156 [1.087, 1.234] | 1.013 [0.904, 1.140] | 1.177 [1.100, 1.267] | 1.160 [1.091, 1.241] | 1.023 [0.636, 1.527] | 1.045 [0.971, 1.128] | 1.192 [1.103, 1.297] | 1.361 [1.042, 1.767] |
| STREAM † (sees robot) | 0.940 [0.888, 0.996] | 0.864 [0.770, 0.977] | 0.952 [0.895, 1.013] | 0.943 [0.891, 0.999] | 0.870 [0.538, 1.307] | 0.993 [0.917, 1.080] | 0.904 [0.841, 0.973] | 1.145 [0.834, 1.491] |
| STREAM † robot-blind | 1.148 [1.074, 1.225] | 2.449 [2.250, 2.649] | 0.955 [0.898, 1.017] | 1.158 [1.082, 1.239] | 0.867 [0.541, 1.272] | 1.187 [1.090, 1.306] | 1.132 [1.036, 1.233] | 1.128 [0.821, 1.461] |
| STREAM † mirrored-robot control | 0.948 [0.895, 1.004] | 0.884 [0.790, 0.996] | 0.958 [0.899, 1.020] | 0.952 [0.899, 1.008] | 0.856 [0.516, 1.287] | 1.004 [0.927, 1.088] | 0.912 [0.847, 0.981] | 1.131 [0.821, 1.481] |
| STREAM goal-free (sees robot) | 1.275 [1.212, 1.339] | 1.171 [1.039, 1.340] | 1.291 [1.225, 1.363] | 1.273 [1.211, 1.339] | 1.352 [0.820, 1.930] | 1.269 [1.177, 1.371] | 1.257 [1.180, 1.342] | 1.622 [1.229, 2.042] |
| STREAM goal-free robot-blind | 1.458 [1.379, 1.538] | 2.665 [2.465, 2.865] | 1.278 [1.213, 1.348] | 1.463 [1.382, 1.546] | 1.308 [0.814, 1.816] | 1.431 [1.322, 1.554] | 1.468 [1.364, 1.576] | 1.488 [1.155, 1.825] |
| STREAM goal-free mirrored-robot control | 1.282 [1.220, 1.347] | 1.210 [1.065, 1.394] | 1.293 [1.226, 1.364] | 1.279 [1.218, 1.344] | 1.357 [0.810, 1.963] | 1.277 [1.182, 1.384] | 1.268 [1.193, 1.352] | 1.549 [1.171, 1.991] |

Scored agents: all 1204, lone ped 156, 2+ peds 1048, stationary 1162, moving 42, avoid 354, neutral 801, attract 49


### Robot-present test windows, 4.8 s: ADE (m)

| Method | all | lone ped | 2+ peds | stationary | moving | avoid | neutral | attract |
|---|---|---|---|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| CV | 0.694 [0.659, 0.729] | 0.640 [0.573, 0.712] | 0.703 [0.664, 0.741] | 0.693 [0.656, 0.728] | 0.746 [0.562, 0.939] | 0.797 [0.737, 0.863] | 0.642 [0.602, 0.681] | 0.741 [0.580, 0.904] |
| SFM † | 0.626 [0.598, 0.654] | 0.569 [0.515, 0.633] | 0.635 [0.605, 0.665] | 0.628 [0.600, 0.656] | 0.571 [0.422, 0.787] | 0.642 [0.599, 0.688] | 0.612 [0.580, 0.649] | 0.750 [0.546, 0.982] |
| ORCA † | 0.704 [0.673, 0.737] | 0.619 [0.568, 0.674] | 0.717 [0.682, 0.755] | 0.707 [0.675, 0.741] | 0.622 [0.479, 0.787] | 0.671 [0.635, 0.712] | 0.716 [0.676, 0.765] | 0.783 [0.634, 0.964] |
| STREAM † (sees robot) | 0.555 [0.532, 0.578] | 0.530 [0.486, 0.579] | 0.559 [0.534, 0.585] | 0.556 [0.533, 0.580] | 0.536 [0.415, 0.682] | 0.608 [0.574, 0.646] | 0.526 [0.497, 0.554] | 0.627 [0.479, 0.775] |
| STREAM † robot-blind | 0.660 [0.630, 0.693] | 1.334 [1.258, 1.411] | 0.560 [0.535, 0.586] | 0.664 [0.633, 0.699] | 0.532 [0.414, 0.669] | 0.702 [0.658, 0.750] | 0.641 [0.601, 0.683] | 0.630 [0.483, 0.769] |
| STREAM † mirrored-robot control | 0.558 [0.535, 0.581] | 0.539 [0.495, 0.586] | 0.560 [0.535, 0.586] | 0.559 [0.535, 0.583] | 0.528 [0.406, 0.675] | 0.613 [0.579, 0.650] | 0.527 [0.499, 0.556] | 0.620 [0.475, 0.763] |
| STREAM goal-free (sees robot) | 0.693 [0.667, 0.721] | 0.658 [0.604, 0.718] | 0.699 [0.670, 0.730] | 0.691 [0.664, 0.718] | 0.766 [0.588, 0.939] | 0.739 [0.697, 0.789] | 0.666 [0.635, 0.699] | 0.792 [0.624, 0.958] |
| STREAM goal-free robot-blind | 0.783 [0.751, 0.816] | 1.383 [1.313, 1.457] | 0.693 [0.665, 0.723] | 0.783 [0.751, 0.817] | 0.765 [0.590, 0.924] | 0.820 [0.772, 0.873] | 0.766 [0.725, 0.810] | 0.750 [0.602, 0.892] |
| STREAM goal-free mirrored-robot control | 0.695 [0.668, 0.721] | 0.674 [0.616, 0.739] | 0.698 [0.669, 0.727] | 0.692 [0.666, 0.719] | 0.779 [0.592, 0.965] | 0.742 [0.701, 0.793] | 0.667 [0.637, 0.700] | 0.768 [0.601, 0.954] |

Scored agents: all 2523, lone ped 327, 2+ peds 2196, stationary 2442, moving 81, avoid 807, neutral 1636, attract 80


### Robot response metrics, 8 s (all scored agents)

min clearance to the robot (mean, m), |predicted - real| min clearance, max lateral deviation (m), |predicted - real| lateral deviation, robot overlap rate (centre distance < 0.5 m)

| Method | clearance | clearance err | lateral | lateral err | overlap |
|---|---|---|---|---|---|
| Real | 6.726 [6.217, 7.257] | 0.000 [0.000, 0.000] | 1.789 [1.692, 1.886] | 0.000 [0.000, 0.000] | 0.008 [0.003, 0.015] |
| CV | 6.479 [5.995, 6.984] | 0.599 [0.499, 0.719] | 0.000 [0.000, 0.000] | 1.789 [1.692, 1.886] | 0.013 [0.007, 0.021] |
| SFM † | 6.945 [6.402, 7.502] | 0.472 [0.392, 0.563] | 1.967 [1.819, 2.135] | 0.678 [0.592, 0.784] | 0.001 [0.000, 0.003] |
| ORCA † | 6.962 [6.406, 7.521] | 0.535 [0.448, 0.633] | 1.996 [1.845, 2.163] | 0.648 [0.558, 0.758] | 0.000 [0.000, 0.000] |
| STREAM † (sees robot) | 6.739 [6.210, 7.278] | 0.361 [0.307, 0.422] | 1.431 [1.335, 1.543] | 0.659 [0.591, 0.732] | 0.010 [0.005, 0.016] |
| STREAM † robot-blind | 6.805 [6.276, 7.352] | 0.420 [0.360, 0.489] | 1.385 [1.289, 1.495] | 0.707 [0.637, 0.782] | 0.013 [0.006, 0.020] |
| STREAM † mirrored-robot control | 6.741 [6.215, 7.283] | 0.360 [0.303, 0.425] | 1.430 [1.333, 1.542] | 0.667 [0.599, 0.741] | 0.014 [0.008, 0.022] |
| STREAM goal-free (sees robot) | 6.471 [6.001, 6.984] | 0.567 [0.476, 0.673] | 0.621 [0.582, 0.662] | 1.336 [1.249, 1.423] | 0.007 [0.003, 0.012] |
| STREAM goal-free robot-blind | 6.580 [6.095, 7.080] | 0.622 [0.530, 0.731] | 0.610 [0.573, 0.650] | 1.341 [1.254, 1.429] | 0.013 [0.007, 0.020] |
| STREAM goal-free mirrored-robot control | 6.485 [6.010, 6.992] | 0.568 [0.477, 0.671] | 0.616 [0.579, 0.657] | 1.343 [1.257, 1.431] | 0.015 [0.009, 0.022] |

Scored agents: clearance 1204, clearance err 1204, lateral 1204, lateral err 1204, overlap 1204


### By label (2+ pedestrian windows), 8 s


**avoid**

| Method | ADE | clearance | clearance err | lateral | lateral err |
|---|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 3.539 [3.243, 3.875] | 0.000 [0.000, 0.000] | 1.767 [1.587, 1.950] | 0.000 [0.000, 0.000] |
| CV | 1.504 [1.374, 1.650] | 3.569 [3.267, 3.904] | 0.367 [0.275, 0.475] | 0.000 [0.000, 0.000] | 1.767 [1.587, 1.950] |
| SFM † | 1.085 [0.988, 1.189] | 3.403 [3.114, 3.739] | 0.281 [0.223, 0.346] | 1.472 [1.325, 1.618] | 0.525 [0.456, 0.605] |
| ORCA † | 1.073 [0.988, 1.166] | 3.312 [3.017, 3.657] | 0.343 [0.282, 0.412] | 1.518 [1.366, 1.671] | 0.442 [0.382, 0.510] |
| STREAM † (sees robot) | 1.025 [0.938, 1.124] | 3.396 [3.103, 3.731] | 0.306 [0.239, 0.380] | 1.253 [1.132, 1.369] | 0.662 [0.574, 0.759] |
| STREAM † robot-blind | 1.030 [0.942, 1.130] | 3.402 [3.108, 3.736] | 0.306 [0.240, 0.380] | 1.244 [1.121, 1.359] | 0.672 [0.586, 0.770] |
| STREAM † mirrored-robot control | 1.034 [0.947, 1.133] | 3.400 [3.105, 3.733] | 0.300 [0.236, 0.373] | 1.243 [1.121, 1.357] | 0.675 [0.589, 0.771] |
| STREAM goal-free (sees robot) | 1.303 [1.202, 1.417] | 3.483 [3.189, 3.808] | 0.353 [0.273, 0.444] | 0.752 [0.672, 0.834] | 1.217 [1.065, 1.379] |
| STREAM goal-free robot-blind | 1.274 [1.179, 1.383] | 3.499 [3.201, 3.825] | 0.356 [0.275, 0.450] | 0.696 [0.629, 0.765] | 1.246 [1.092, 1.409] |
| STREAM goal-free mirrored-robot control | 1.297 [1.194, 1.413] | 3.504 [3.208, 3.830] | 0.348 [0.270, 0.443] | 0.706 [0.636, 0.777] | 1.248 [1.093, 1.405] |

Scored agents: ADE 302, clearance 302, clearance err 302, lateral 302, lateral err 302


**neutral**

| Method | ADE | clearance | clearance err | lateral | lateral err |
|---|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 8.531 [7.860, 9.196] | 0.000 [0.000, 0.000] | 1.859 [1.714, 2.012] | 0.000 [0.000, 0.000] |
| CV | 1.294 [1.198, 1.402] | 8.141 [7.483, 8.793] | 0.706 [0.556, 0.892] | 0.000 [0.000, 0.000] | 1.859 [1.714, 2.012] |
| SFM † | 1.133 [1.040, 1.243] | 8.930 [8.227, 9.622] | 0.601 [0.474, 0.738] | 2.274 [2.043, 2.542] | 0.783 [0.644, 0.953] |
| ORCA † | 1.218 [1.118, 1.338] | 9.000 [8.293, 9.694] | 0.665 [0.529, 0.811] | 2.302 [2.060, 2.575] | 0.781 [0.636, 0.956] |
| STREAM † (sees robot) | 0.915 [0.846, 0.993] | 8.621 [7.929, 9.294] | 0.399 [0.316, 0.494] | 1.562 [1.410, 1.751] | 0.694 [0.595, 0.811] |
| STREAM † robot-blind | 0.917 [0.848, 0.997] | 8.620 [7.925, 9.294] | 0.398 [0.314, 0.494] | 1.562 [1.409, 1.748] | 0.697 [0.599, 0.812] |
| STREAM † mirrored-robot control | 0.921 [0.849, 1.002] | 8.617 [7.924, 9.284] | 0.403 [0.316, 0.506] | 1.565 [1.413, 1.755] | 0.697 [0.596, 0.812] |
| STREAM goal-free (sees robot) | 1.275 [1.191, 1.369] | 8.179 [7.531, 8.829] | 0.681 [0.543, 0.852] | 0.576 [0.533, 0.624] | 1.442 [1.313, 1.576] |
| STREAM goal-free robot-blind | 1.273 [1.190, 1.367] | 8.184 [7.537, 8.833] | 0.686 [0.546, 0.858] | 0.587 [0.540, 0.640] | 1.444 [1.316, 1.581] |
| STREAM goal-free mirrored-robot control | 1.285 [1.204, 1.380] | 8.196 [7.549, 8.841] | 0.680 [0.543, 0.851] | 0.601 [0.555, 0.652] | 1.441 [1.314, 1.574] |

Scored agents: ADE 702, clearance 702, clearance err 702, lateral 702, lateral err 702


**attract**

| Method | ADE | clearance | clearance err | lateral | lateral err |
|---|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 3.038 [2.359, 3.704] | 0.000 [0.000, 0.000] | 2.277 [1.747, 2.932] | 0.000 [0.000, 0.000] |
| CV | 1.589 [1.160, 2.053] | 3.313 [2.355, 4.279] | 0.868 [0.435, 1.513] | 0.000 [0.000, 0.000] | 2.277 [1.747, 2.932] |
| SFM † | 1.080 [0.775, 1.449] | 3.385 [2.634, 4.011] | 0.440 [0.227, 0.680] | 2.321 [1.864, 2.815] | 0.812 [0.622, 1.014] |
| ORCA † | 1.236 [1.005, 1.550] | 3.443 [2.577, 4.102] | 0.561 [0.263, 0.872] | 2.411 [1.873, 2.872] | 0.748 [0.482, 1.002] |
| STREAM † (sees robot) | 1.028 [0.775, 1.289] | 3.131 [2.293, 3.800] | 0.416 [0.242, 0.570] | 1.649 [1.342, 1.936] | 0.831 [0.528, 1.243] |
| STREAM † robot-blind | 1.031 [0.767, 1.307] | 3.121 [2.290, 3.792] | 0.409 [0.241, 0.564] | 1.678 [1.384, 1.943] | 0.831 [0.515, 1.257] |
| STREAM † mirrored-robot control | 1.020 [0.764, 1.289] | 3.117 [2.278, 3.788] | 0.413 [0.243, 0.569] | 1.680 [1.385, 1.962] | 0.826 [0.500, 1.267] |
| STREAM goal-free (sees robot) | 1.456 [1.153, 1.761] | 3.075 [2.283, 3.765] | 0.593 [0.368, 0.817] | 0.883 [0.631, 1.182] | 1.578 [1.125, 2.170] |
| STREAM goal-free robot-blind | 1.395 [1.111, 1.674] | 3.054 [2.226, 3.751] | 0.578 [0.345, 0.809] | 0.850 [0.617, 1.136] | 1.554 [1.109, 2.127] |
| STREAM goal-free mirrored-robot control | 1.392 [1.106, 1.689] | 3.061 [2.228, 3.755] | 0.588 [0.351, 0.827] | 0.807 [0.584, 1.073] | 1.592 [1.128, 2.193] |

Scored agents: ADE 44, clearance 44, clearance err 44, lateral 44, lateral err 44


### Paired differences (a - b), 8 s, per training seed (95% block-bootstrap CI)

| a - b | slice | metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| STREAM † (sees robot) - STREAM † robot-blind | all | ade | -0.181 [-0.234, -0.133] | -0.306 [-0.396, -0.225] | -0.137 [-0.177, -0.102] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | all | clr_err | -0.047 [-0.072, -0.026] | -0.103 [-0.159, -0.057] | -0.026 [-0.041, -0.014] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | all | lat_err | -0.031 [-0.047, -0.017] | -0.067 [-0.091, -0.046] | -0.044 [-0.064, -0.026] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | lone | ade | -1.397 [-1.600, -1.195] | -2.368 [-2.673, -2.040] | -0.989 [-1.167, -0.815] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | lone | clr_err | -0.354 [-0.506, -0.219] | -0.854 [-1.167, -0.556] | -0.184 [-0.285, -0.097] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | lone | lat_err | -0.206 [-0.297, -0.121] | -0.529 [-0.655, -0.411] | -0.271 [-0.378, -0.173] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | multi | ade | +0.000 [-0.006, +0.007] | +0.001 [-0.005, +0.008] | -0.010 [-0.018, -0.003] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi | clr_err | -0.001 [-0.006, +0.003] | +0.008 [+0.003, +0.014] | -0.003 [-0.007, +0.002] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi | lat_err | -0.005 [-0.014, +0.003] | +0.002 [-0.005, +0.010] | -0.011 [-0.023, +0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/stationary | ade | +0.001 [-0.006, +0.007] | +0.002 [-0.005, +0.008] | -0.010 [-0.018, -0.003] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/stationary | clr_err | -0.001 [-0.006, +0.004] | +0.009 [+0.003, +0.015] | -0.003 [-0.007, +0.003] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/stationary | lat_err | -0.005 [-0.014, +0.004] | +0.002 [-0.005, +0.011] | -0.010 [-0.023, +0.002] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/moving | ade | -0.021 [-0.059, +0.004] | -0.011 [-0.029, +0.008] | -0.011 [-0.034, +0.007] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/moving | clr_err | -0.007 [-0.036, +0.017] | -0.000 [-0.010, +0.011] | -0.008 [-0.019, +0.005] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/moving | lat_err | -0.020 [-0.059, +0.012] | -0.010 [-0.028, +0.015] | -0.028 [-0.060, -0.004] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/avoid | ade | +0.000 [-0.014, +0.013] | -0.004 [-0.019, +0.012] | -0.011 [-0.025, +0.004] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/avoid | clr_err | -0.008 [-0.017, -0.000] | +0.005 [-0.004, +0.015] | +0.003 [-0.003, +0.011] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/avoid | lat_err | -0.005 [-0.024, +0.014] | -0.013 [-0.028, +0.001] | -0.010 [-0.026, +0.007] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/neutral | ade | -0.001 [-0.007, +0.006] | +0.004 [-0.002, +0.010] | -0.010 [-0.018, -0.002] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/neutral | clr_err | -0.000 [-0.005, +0.005] | +0.009 [+0.003, +0.017] | -0.004 [-0.011, +0.002] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/neutral | lat_err | -0.006 [-0.015, +0.004] | +0.007 [-0.002, +0.017] | -0.010 [-0.026, +0.005] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/attract | ade | +0.010 [-0.032, +0.045] | -0.009 [-0.045, +0.035] | -0.008 [-0.044, +0.030] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/attract | clr_err | +0.026 [-0.004, +0.053] | +0.012 [-0.019, +0.038] | -0.016 [-0.040, +0.011] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/attract | lat_err | +0.000 [-0.060, +0.072] | +0.019 [-0.065, +0.121] | -0.021 [-0.087, +0.065] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near | ade | +0.011 [-0.017, +0.040] | -0.010 [-0.041, +0.028] | +0.016 [-0.014, +0.049] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near | clr_err | -0.016 [-0.033, +0.003] | -0.007 [-0.028, +0.017] | -0.020 [-0.035, -0.005] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near | lat_err | +0.006 [-0.030, +0.045] | -0.014 [-0.045, +0.019] | +0.008 [-0.034, +0.059] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near/avoid | ade | +0.018 [-0.014, +0.052] | -0.009 [-0.069, +0.052] | +0.009 [-0.035, +0.061] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near/avoid | clr_err | -0.023 [-0.040, -0.008] | -0.017 [-0.049, +0.019] | -0.012 [-0.030, +0.013] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near/avoid | lat_err | +0.007 [-0.046, +0.068] | -0.040 [-0.098, +0.015] | -0.017 [-0.068, +0.048] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | all | ade | -0.008 [-0.016, -0.002] | -0.003 [-0.009, +0.003] | -0.013 [-0.020, -0.006] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | all | clr_err | -0.002 [-0.012, +0.005] | +0.007 [-0.001, +0.014] | -0.001 [-0.011, +0.007] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | all | lat_err | -0.008 [-0.018, +0.001] | -0.006 [-0.014, +0.001] | -0.009 [-0.018, -0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | lone | ade | -0.027 [-0.038, -0.014] | +0.015 [-0.001, +0.030] | -0.047 [-0.064, -0.030] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | lone | clr_err | -0.003 [-0.014, +0.006] | +0.039 [+0.019, +0.059] | +0.004 [-0.008, +0.015] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | lone | lat_err | -0.025 [-0.042, -0.010] | -0.016 [-0.040, +0.008] | -0.036 [-0.054, -0.021] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi | ade | -0.005 [-0.014, +0.002] | -0.006 [-0.013, +0.001] | -0.008 [-0.015, -0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi | clr_err | -0.002 [-0.013, +0.007] | +0.002 [-0.006, +0.009] | -0.002 [-0.013, +0.007] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi | lat_err | -0.006 [-0.016, +0.005] | -0.005 [-0.012, +0.002] | -0.005 [-0.014, +0.005] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/stationary | ade | -0.006 [-0.015, +0.002] | -0.006 [-0.013, +0.001] | -0.008 [-0.015, -0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/stationary | clr_err | -0.002 [-0.013, +0.007] | +0.002 [-0.006, +0.009] | -0.001 [-0.013, +0.008] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/stationary | lat_err | -0.005 [-0.016, +0.006] | -0.005 [-0.012, +0.003] | -0.005 [-0.014, +0.005] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/moving | ade | +0.016 [-0.011, +0.061] | -0.002 [-0.016, +0.016] | +0.003 [-0.012, +0.025] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/moving | clr_err | -0.001 [-0.011, +0.012] | +0.011 [-0.003, +0.030] | -0.014 [-0.029, -0.003] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/moving | lat_err | -0.029 [-0.084, +0.003] | -0.013 [-0.045, +0.016] | -0.023 [-0.041, -0.006] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/avoid | ade | -0.003 [-0.013, +0.006] | -0.010 [-0.023, +0.002] | -0.014 [-0.027, -0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/avoid | clr_err | +0.001 [-0.008, +0.011] | +0.006 [-0.004, +0.017] | +0.011 [+0.004, +0.020] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/avoid | lat_err | -0.007 [-0.026, +0.011] | -0.019 [-0.033, -0.006] | -0.012 [-0.026, +0.003] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/neutral | ade | -0.007 [-0.019, +0.004] | -0.005 [-0.013, +0.004] | -0.007 [-0.016, +0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/neutral | clr_err | -0.004 [-0.020, +0.007] | +0.000 [-0.011, +0.009] | -0.006 [-0.023, +0.006] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/neutral | lat_err | -0.006 [-0.019, +0.007] | -0.000 [-0.009, +0.008] | -0.002 [-0.014, +0.010] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/attract | ade | +0.003 [-0.023, +0.028] | +0.007 [-0.037, +0.051] | +0.016 [-0.029, +0.076] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/attract | clr_err | +0.014 [-0.010, +0.040] | +0.011 [-0.019, +0.038] | -0.014 [-0.035, +0.015] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/attract | lat_err | +0.009 [-0.058, +0.081] | +0.013 [-0.073, +0.123] | -0.007 [-0.066, +0.068] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near | ade | +0.004 [-0.021, +0.030] | -0.027 [-0.058, +0.001] | +0.009 [-0.020, +0.042] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near | clr_err | -0.009 [-0.024, +0.006] | -0.002 [-0.019, +0.018] | -0.009 [-0.023, +0.005] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near | lat_err | +0.012 [-0.025, +0.052] | -0.020 [-0.043, +0.003] | +0.013 [-0.020, +0.054] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near/avoid | ade | -0.001 [-0.030, +0.030] | -0.049 [-0.106, -0.005] | -0.005 [-0.039, +0.030] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near/avoid | clr_err | -0.017 [-0.031, -0.003] | -0.012 [-0.037, +0.019] | -0.000 [-0.019, +0.029] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near/avoid | lat_err | +0.017 [-0.040, +0.082] | -0.043 [-0.090, -0.004] | -0.009 [-0.047, +0.033] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | all | ade | -0.173 [-0.227, -0.125] | -0.303 [-0.392, -0.221] | -0.124 [-0.164, -0.089] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | all | clr_err | -0.045 [-0.070, -0.023] | -0.110 [-0.166, -0.064] | -0.025 [-0.041, -0.010] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | all | lat_err | -0.023 [-0.039, -0.007] | -0.061 [-0.086, -0.039] | -0.035 [-0.053, -0.018] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | lone | ade | -1.371 [-1.575, -1.169] | -2.383 [-2.689, -2.058] | -0.941 [-1.122, -0.769] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | lone | clr_err | -0.351 [-0.502, -0.218] | -0.894 [-1.208, -0.592] | -0.188 [-0.285, -0.104] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | lone | lat_err | -0.181 [-0.271, -0.092] | -0.513 [-0.641, -0.393] | -0.235 [-0.344, -0.133] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi | ade | +0.005 [-0.003, +0.014] | +0.007 [-0.000, +0.016] | -0.003 [-0.010, +0.005] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi | clr_err | +0.001 [-0.007, +0.011] | +0.006 [-0.000, +0.014] | -0.001 [-0.009, +0.010] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi | lat_err | +0.000 [-0.011, +0.012] | +0.007 [+0.000, +0.014] | -0.005 [-0.015, +0.005] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/stationary | ade | +0.007 [-0.002, +0.016] | +0.007 [-0.000, +0.016] | -0.002 [-0.010, +0.006] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/stationary | clr_err | +0.001 [-0.007, +0.011] | +0.007 [-0.000, +0.015] | -0.001 [-0.010, +0.010] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/stationary | lat_err | +0.000 [-0.012, +0.012] | +0.007 [-0.000, +0.015] | -0.005 [-0.016, +0.005] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/moving | ade | -0.037 [-0.092, -0.000] | -0.009 [-0.026, +0.008] | -0.014 [-0.037, +0.005] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/moving | clr_err | -0.005 [-0.035, +0.017] | -0.011 [-0.033, +0.009] | +0.006 [-0.002, +0.016] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/moving | lat_err | +0.009 [-0.024, +0.031] | +0.003 [-0.016, +0.022] | -0.005 [-0.024, +0.014] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/avoid | ade | +0.004 [-0.008, +0.014] | +0.006 [-0.008, +0.024] | +0.003 [-0.006, +0.012] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/avoid | clr_err | -0.009 [-0.018, -0.001] | -0.001 [-0.007, +0.006] | -0.008 [-0.014, -0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/avoid | lat_err | +0.002 [-0.011, +0.014] | +0.007 [-0.003, +0.017] | +0.002 [-0.009, +0.012] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/neutral | ade | +0.006 [-0.005, +0.018] | +0.009 [+0.000, +0.018] | -0.004 [-0.013, +0.006] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/neutral | clr_err | +0.004 [-0.007, +0.018] | +0.009 [+0.001, +0.021] | +0.002 [-0.010, +0.018] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/neutral | lat_err | +0.000 [-0.015, +0.016] | +0.007 [-0.002, +0.017] | -0.008 [-0.022, +0.006] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/attract | ade | +0.007 [-0.023, +0.036] | -0.015 [-0.050, +0.012] | -0.024 [-0.065, +0.007] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/attract | clr_err | +0.012 [-0.002, +0.024] | +0.001 [-0.019, +0.017] | -0.002 [-0.016, +0.009] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/attract | lat_err | -0.009 [-0.076, +0.042] | +0.006 [-0.036, +0.044] | -0.014 [-0.049, +0.030] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near | ade | +0.007 [-0.008, +0.021] | +0.017 [-0.015, +0.060] | +0.007 [-0.016, +0.033] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near | clr_err | -0.006 [-0.018, +0.004] | -0.005 [-0.016, +0.006] | -0.010 [-0.020, -0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near | lat_err | -0.006 [-0.025, +0.014] | +0.006 [-0.012, +0.024] | -0.005 [-0.024, +0.017] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near/avoid | ade | +0.019 [+0.003, +0.036] | +0.040 [-0.012, +0.114] | +0.014 [-0.013, +0.054] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near/avoid | clr_err | -0.006 [-0.020, +0.005] | -0.005 [-0.021, +0.008] | -0.012 [-0.023, -0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near/avoid | lat_err | -0.010 [-0.034, +0.016] | +0.002 [-0.022, +0.028] | -0.007 [-0.037, +0.027] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | all | ade | -0.133 [-0.184, -0.087] | -0.315 [-0.411, -0.228] | -0.100 [-0.138, -0.064] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | all | clr_err | -0.027 [-0.053, -0.006] | -0.124 [-0.182, -0.078] | -0.016 [-0.029, -0.002] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | all | lat_err | -0.005 [-0.022, +0.013] | +0.000 [-0.013, +0.014] | -0.011 [-0.028, +0.006] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | lone | ade | -1.229 [-1.435, -1.013] | -2.453 [-2.797, -2.073] | -0.798 [-0.989, -0.608] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | lone | clr_err | -0.226 [-0.385, -0.081] | -0.920 [-1.245, -0.618] | -0.067 [-0.162, +0.018] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | lone | lat_err | -0.110 [-0.168, -0.050] | +0.090 [+0.050, +0.131] | +0.072 [+0.017, +0.124] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi | ade | +0.031 [+0.017, +0.046] | +0.003 [-0.006, +0.013] | +0.004 [-0.008, +0.017] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi | clr_err | +0.003 [-0.006, +0.011] | -0.005 [-0.013, +0.002] | -0.008 [-0.015, -0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi | lat_err | +0.011 [-0.007, +0.029] | -0.013 [-0.027, +0.001] | -0.024 [-0.041, -0.005] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/stationary | ade | +0.031 [+0.018, +0.047] | +0.004 [-0.006, +0.014] | +0.005 [-0.008, +0.018] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/stationary | clr_err | +0.002 [-0.007, +0.011] | -0.006 [-0.014, +0.001] | -0.009 [-0.016, -0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/stationary | lat_err | +0.011 [-0.007, +0.030] | -0.012 [-0.026, +0.002] | -0.025 [-0.043, -0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/moving | ade | +0.002 [-0.023, +0.029] | -0.015 [-0.033, +0.002] | -0.019 [-0.036, -0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/moving | clr_err | +0.023 [+0.004, +0.050] | +0.024 [-0.004, +0.057] | +0.015 [-0.010, +0.041] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/moving | lat_err | +0.004 [-0.051, +0.048] | -0.039 [-0.099, +0.009] | +0.023 [-0.055, +0.079] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/avoid | ade | +0.058 [+0.025, +0.101] | +0.016 [-0.004, +0.039] | +0.014 [-0.010, +0.040] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/avoid | clr_err | +0.006 [-0.009, +0.023] | -0.002 [-0.012, +0.009] | -0.014 [-0.024, -0.004] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/avoid | lat_err | -0.025 [-0.069, +0.019] | -0.013 [-0.046, +0.020] | -0.048 [-0.090, -0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/neutral | ade | +0.016 [+0.004, +0.030] | -0.004 [-0.014, +0.006] | -0.005 [-0.017, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/neutral | clr_err | +0.000 [-0.008, +0.010] | -0.008 [-0.018, +0.001] | -0.007 [-0.017, +0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/neutral | lat_err | +0.023 [+0.007, +0.039] | -0.013 [-0.027, +0.000] | -0.016 [-0.036, +0.003] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/attract | ade | +0.067 [-0.011, +0.155] | +0.030 [-0.039, +0.100] | +0.086 [+0.023, +0.170] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/attract | clr_err | +0.013 [-0.046, +0.080] | +0.015 [-0.020, +0.059] | +0.018 [-0.023, +0.068] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/attract | lat_err | +0.062 [-0.070, +0.207] | -0.018 [-0.120, +0.110] | +0.030 [-0.057, +0.138] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near | ade | +0.107 [+0.022, +0.212] | +0.043 [-0.013, +0.105] | +0.027 [-0.035, +0.097] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near | clr_err | -0.005 [-0.039, +0.043] | +0.003 [-0.020, +0.031] | -0.007 [-0.027, +0.018] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near | lat_err | +0.002 [-0.096, +0.106] | +0.015 [-0.057, +0.089] | -0.013 [-0.104, +0.081] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near/avoid | ade | +0.091 [-0.025, +0.256] | +0.041 [-0.031, +0.122] | +0.009 [-0.075, +0.109] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near/avoid | clr_err | -0.028 [-0.068, +0.022] | -0.001 [-0.028, +0.039] | -0.018 [-0.037, +0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near/avoid | lat_err | -0.061 [-0.206, +0.106] | -0.017 [-0.106, +0.082] | -0.083 [-0.201, +0.040] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | all | ade | +0.007 [-0.008, +0.022] | -0.016 [-0.030, +0.001] | -0.011 [-0.023, +0.000] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | all | clr_err | +0.006 [-0.006, +0.019] | -0.003 [-0.013, +0.008] | -0.007 [-0.015, +0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | all | lat_err | -0.004 [-0.022, +0.015] | -0.003 [-0.016, +0.010] | -0.014 [-0.030, +0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | lone | ade | -0.026 [-0.058, +0.005] | -0.031 [-0.086, +0.033] | -0.058 [-0.086, -0.029] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | lone | clr_err | -0.017 [-0.050, +0.017] | -0.019 [-0.039, -0.002] | -0.035 [-0.059, -0.015] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | lone | lat_err | +0.020 [-0.026, +0.067] | -0.001 [-0.038, +0.036] | +0.003 [-0.043, +0.048] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi | ade | +0.012 [-0.004, +0.028] | -0.014 [-0.027, +0.000] | -0.004 [-0.017, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi | clr_err | +0.010 [-0.003, +0.022] | -0.000 [-0.011, +0.012] | -0.003 [-0.012, +0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi | lat_err | -0.007 [-0.028, +0.012] | -0.003 [-0.017, +0.010] | -0.017 [-0.034, -0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/stationary | ade | +0.011 [-0.005, +0.028] | -0.015 [-0.029, -0.001] | -0.005 [-0.018, +0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/stationary | clr_err | +0.010 [-0.004, +0.023] | -0.001 [-0.013, +0.011] | -0.003 [-0.012, +0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/stationary | lat_err | -0.007 [-0.028, +0.012] | -0.004 [-0.017, +0.010] | -0.019 [-0.036, -0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/moving | ade | +0.024 [-0.003, +0.058] | +0.020 [-0.008, +0.061] | +0.031 [-0.002, +0.074] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/moving | clr_err | +0.018 [-0.001, +0.044] | +0.033 [+0.005, +0.072] | +0.005 [-0.026, +0.036] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/moving | lat_err | -0.010 [-0.097, +0.057] | +0.002 [-0.043, +0.060] | +0.049 [+0.012, +0.081] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/avoid | ade | +0.022 [-0.007, +0.051] | -0.001 [-0.024, +0.021] | -0.002 [-0.029, +0.027] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/avoid | clr_err | +0.016 [-0.002, +0.039] | +0.005 [-0.008, +0.019] | -0.006 [-0.020, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/avoid | lat_err | -0.019 [-0.063, +0.027] | -0.024 [-0.054, +0.008] | -0.051 [-0.090, -0.012] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/neutral | ade | +0.003 [-0.017, +0.020] | -0.023 [-0.039, -0.009] | -0.009 [-0.024, +0.006] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/neutral | clr_err | +0.007 [-0.009, +0.022] | -0.002 [-0.017, +0.015] | -0.002 [-0.015, +0.011] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/neutral | lat_err | +0.001 [-0.024, +0.023] | +0.005 [-0.009, +0.020] | -0.004 [-0.023, +0.014] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/attract | ade | +0.077 [-0.015, +0.203] | +0.059 [-0.032, +0.194] | +0.055 [+0.025, +0.091] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/attract | clr_err | +0.015 [-0.046, +0.092] | -0.011 [-0.041, +0.018] | +0.013 [-0.027, +0.058] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/attract | lat_err | -0.056 [-0.168, +0.051] | -0.005 [-0.076, +0.096] | +0.018 [-0.073, +0.114] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near | ade | +0.050 [-0.018, +0.130] | +0.019 [-0.049, +0.087] | +0.004 [-0.061, +0.074] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near | clr_err | +0.011 [-0.025, +0.057] | +0.004 [-0.017, +0.030] | -0.007 [-0.028, +0.019] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near | lat_err | -0.041 [-0.124, +0.049] | -0.001 [-0.063, +0.058] | -0.050 [-0.122, +0.024] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near/avoid | ade | +0.002 [-0.072, +0.089] | -0.023 [-0.119, +0.057] | -0.030 [-0.130, +0.081] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near/avoid | clr_err | -0.019 [-0.059, +0.032] | -0.002 [-0.029, +0.034] | -0.017 [-0.040, +0.005] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near/avoid | lat_err | -0.101 [-0.224, +0.044] | -0.042 [-0.119, +0.037] | -0.097 [-0.191, +0.006] | no |


### Paired differences (a - b), 4.8 s, per training seed (95% block-bootstrap CI)

| a - b | slice | metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| STREAM † (sees robot) - STREAM † robot-blind | all | ade | -0.088 [-0.109, -0.069] | -0.156 [-0.193, -0.123] | -0.072 [-0.088, -0.058] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | all | clr_err | -0.025 [-0.036, -0.015] | -0.062 [-0.087, -0.041] | -0.024 [-0.034, -0.015] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | all | lat_err | -0.014 [-0.020, -0.009] | -0.033 [-0.042, -0.025] | -0.026 [-0.034, -0.019] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | lone | ade | -0.682 [-0.761, -0.604] | -1.197 [-1.321, -1.072] | -0.531 [-0.602, -0.466] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | lone | clr_err | -0.188 [-0.267, -0.121] | -0.485 [-0.633, -0.343] | -0.171 [-0.237, -0.115] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | lone | lat_err | -0.098 [-0.133, -0.066] | -0.251 [-0.295, -0.209] | -0.185 [-0.229, -0.145] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | multi | ade | +0.001 [-0.002, +0.004] | -0.000 [-0.003, +0.002] | -0.004 [-0.006, -0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi | clr_err | -0.000 [-0.003, +0.002] | +0.001 [-0.002, +0.004] | -0.002 [-0.004, +0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi | lat_err | -0.002 [-0.006, +0.002] | -0.001 [-0.004, +0.003] | -0.002 [-0.006, +0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/stationary | ade | +0.001 [-0.002, +0.005] | -0.000 [-0.003, +0.002] | -0.003 [-0.006, -0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/stationary | clr_err | -0.000 [-0.003, +0.002] | +0.001 [-0.002, +0.004] | -0.002 [-0.004, +0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/stationary | lat_err | -0.002 [-0.005, +0.002] | -0.001 [-0.004, +0.003] | -0.002 [-0.006, +0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/moving | ade | -0.007 [-0.022, +0.008] | -0.000 [-0.014, +0.014] | -0.011 [-0.023, -0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/moving | clr_err | -0.002 [-0.015, +0.009] | -0.000 [-0.014, +0.015] | -0.002 [-0.014, +0.007] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/moving | lat_err | -0.008 [-0.024, +0.004] | +0.000 [-0.010, +0.013] | -0.001 [-0.019, +0.014] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/avoid | ade | -0.000 [-0.005, +0.004] | -0.002 [-0.007, +0.003] | -0.005 [-0.009, -0.000] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/avoid | clr_err | -0.001 [-0.004, +0.003] | -0.000 [-0.005, +0.005] | -0.000 [-0.004, +0.003] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/avoid | lat_err | -0.001 [-0.009, +0.008] | -0.004 [-0.012, +0.002] | -0.003 [-0.009, +0.004] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/neutral | ade | +0.001 [-0.002, +0.006] | +0.001 [-0.002, +0.003] | -0.003 [-0.006, +0.001] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/neutral | clr_err | -0.000 [-0.004, +0.003] | +0.003 [-0.000, +0.006] | -0.002 [-0.005, +0.002] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/neutral | lat_err | -0.003 [-0.006, +0.001] | +0.002 [-0.002, +0.005] | -0.002 [-0.007, +0.003] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/attract | ade | +0.005 [-0.010, +0.019] | -0.011 [-0.027, +0.006] | -0.006 [-0.024, +0.012] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/attract | clr_err | -0.002 [-0.017, +0.013] | -0.017 [-0.041, +0.003] | -0.014 [-0.038, +0.006] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/attract | lat_err | +0.003 [-0.021, +0.028] | -0.011 [-0.047, +0.029] | -0.003 [-0.034, +0.032] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near | ade | -0.006 [-0.017, +0.005] | -0.014 [-0.024, -0.004] | -0.001 [-0.013, +0.011] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near | clr_err | -0.017 [-0.025, -0.008] | -0.014 [-0.025, -0.004] | -0.011 [-0.018, -0.005] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near | lat_err | -0.006 [-0.023, +0.013] | -0.018 [-0.036, +0.001] | -0.010 [-0.026, +0.006] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near/avoid | ade | -0.014 [-0.025, -0.003] | -0.019 [-0.031, -0.006] | -0.008 [-0.024, +0.009] | no |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near/avoid | clr_err | -0.018 [-0.029, -0.008] | -0.020 [-0.039, -0.004] | -0.016 [-0.026, -0.006] | lower (all 3) |
| STREAM † (sees robot) - STREAM † robot-blind | multi/near/avoid | lat_err | -0.007 [-0.029, +0.018] | -0.029 [-0.050, -0.004] | -0.018 [-0.042, +0.009] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | all | ade | -0.002 [-0.006, +0.001] | -0.001 [-0.004, +0.001] | -0.003 [-0.006, -0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | all | clr_err | -0.001 [-0.004, +0.002] | +0.001 [-0.002, +0.003] | -0.001 [-0.005, +0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | all | lat_err | -0.004 [-0.009, -0.000] | -0.002 [-0.006, +0.002] | -0.002 [-0.006, +0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | lone | ade | -0.010 [-0.015, -0.005] | -0.003 [-0.010, +0.004] | -0.013 [-0.020, -0.007] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | lone | clr_err | -0.004 [-0.009, +0.001] | +0.011 [+0.003, +0.019] | -0.008 [-0.015, -0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | lone | lat_err | -0.013 [-0.022, -0.004] | -0.009 [-0.019, +0.001] | -0.009 [-0.018, -0.000] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi | ade | -0.001 [-0.005, +0.003] | -0.001 [-0.004, +0.001] | -0.002 [-0.005, +0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi | clr_err | -0.000 [-0.004, +0.003] | -0.001 [-0.004, +0.002] | -0.000 [-0.004, +0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi | lat_err | -0.003 [-0.008, +0.002] | -0.001 [-0.005, +0.004] | -0.001 [-0.005, +0.003] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/stationary | ade | -0.001 [-0.005, +0.003] | -0.002 [-0.004, +0.001] | -0.002 [-0.005, +0.001] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/stationary | clr_err | -0.001 [-0.004, +0.002] | -0.001 [-0.004, +0.002] | -0.000 [-0.004, +0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/stationary | lat_err | -0.004 [-0.008, +0.001] | -0.001 [-0.005, +0.004] | -0.001 [-0.005, +0.003] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/moving | ade | +0.013 [-0.004, +0.035] | +0.008 [-0.006, +0.027] | -0.004 [-0.016, +0.008] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/moving | clr_err | +0.018 [-0.001, +0.043] | -0.001 [-0.005, +0.005] | -0.002 [-0.021, +0.017] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/moving | lat_err | +0.021 [-0.005, +0.049] | +0.004 [-0.005, +0.015] | +0.003 [-0.010, +0.018] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/avoid | ade | -0.002 [-0.007, +0.003] | -0.004 [-0.009, +0.001] | -0.004 [-0.009, +0.000] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/avoid | clr_err | +0.002 [-0.002, +0.005] | -0.000 [-0.004, +0.004] | +0.002 [-0.001, +0.006] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/avoid | lat_err | -0.007 [-0.015, +0.001] | -0.007 [-0.013, -0.002] | -0.004 [-0.010, +0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/neutral | ade | -0.001 [-0.006, +0.005] | -0.000 [-0.003, +0.003] | -0.001 [-0.005, +0.003] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/neutral | clr_err | -0.001 [-0.006, +0.003] | -0.001 [-0.004, +0.003] | -0.002 [-0.007, +0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/neutral | lat_err | -0.003 [-0.008, +0.003] | +0.002 [-0.003, +0.008] | -0.000 [-0.005, +0.004] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/attract | ade | +0.004 [-0.005, +0.013] | +0.005 [-0.013, +0.022] | +0.006 [-0.014, +0.033] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/attract | clr_err | -0.003 [-0.014, +0.007] | -0.011 [-0.030, +0.007] | -0.001 [-0.022, +0.021] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/attract | lat_err | +0.025 [-0.005, +0.056] | +0.005 [-0.032, +0.042] | +0.008 [-0.023, +0.042] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near | ade | -0.004 [-0.015, +0.009] | -0.016 [-0.030, -0.004] | -0.007 [-0.019, +0.005] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near | clr_err | -0.014 [-0.022, -0.006] | -0.007 [-0.016, +0.000] | -0.008 [-0.014, -0.000] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near | lat_err | -0.006 [-0.022, +0.011] | -0.015 [-0.028, +0.001] | -0.012 [-0.027, +0.004] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near/avoid | ade | -0.008 [-0.022, +0.007] | -0.026 [-0.051, -0.007] | -0.014 [-0.032, +0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near/avoid | clr_err | -0.013 [-0.022, -0.005] | -0.011 [-0.023, +0.001] | -0.012 [-0.021, -0.002] | no |
| STREAM † (sees robot) - STREAM † mirrored-robot control | multi/near/avoid | lat_err | -0.005 [-0.023, +0.017] | -0.021 [-0.037, -0.004] | -0.016 [-0.035, +0.006] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | all | ade | -0.085 [-0.106, -0.067] | -0.154 [-0.191, -0.122] | -0.069 [-0.085, -0.054] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | all | clr_err | -0.024 [-0.036, -0.014] | -0.063 [-0.088, -0.041] | -0.022 [-0.032, -0.014] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | all | lat_err | -0.010 [-0.016, -0.004] | -0.031 [-0.040, -0.024] | -0.024 [-0.031, -0.017] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | lone | ade | -0.672 [-0.751, -0.595] | -1.195 [-1.319, -1.070] | -0.518 [-0.588, -0.451] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | lone | clr_err | -0.183 [-0.263, -0.117] | -0.496 [-0.646, -0.353] | -0.163 [-0.227, -0.108] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | lone | lat_err | -0.086 [-0.119, -0.053] | -0.242 [-0.285, -0.201] | -0.176 [-0.221, -0.136] | lower (all 3) |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi | ade | +0.002 [-0.001, +0.005] | +0.001 [-0.002, +0.004] | -0.002 [-0.004, +0.001] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi | clr_err | -0.000 [-0.003, +0.003] | +0.002 [-0.000, +0.005] | -0.001 [-0.004, +0.002] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi | lat_err | +0.001 [-0.003, +0.006] | +0.000 [-0.004, +0.004] | -0.001 [-0.005, +0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/stationary | ade | +0.003 [-0.001, +0.006] | +0.001 [-0.002, +0.004] | -0.001 [-0.004, +0.001] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/stationary | clr_err | +0.001 [-0.002, +0.004] | +0.002 [-0.000, +0.005] | -0.001 [-0.004, +0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/stationary | lat_err | +0.002 [-0.002, +0.006] | +0.000 [-0.004, +0.004] | -0.001 [-0.005, +0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/moving | ade | -0.019 [-0.038, -0.001] | -0.008 [-0.018, +0.003] | -0.007 [-0.016, +0.000] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/moving | clr_err | -0.020 [-0.047, +0.002] | +0.000 [-0.011, +0.013] | -0.000 [-0.014, +0.010] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/moving | lat_err | -0.030 [-0.061, -0.001] | -0.004 [-0.017, +0.009] | -0.004 [-0.017, +0.006] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/avoid | ade | +0.001 [-0.004, +0.007] | +0.002 [-0.002, +0.007] | -0.001 [-0.005, +0.004] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/avoid | clr_err | -0.002 [-0.005, +0.001] | -0.000 [-0.003, +0.003] | -0.003 [-0.006, +0.001] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/avoid | lat_err | +0.006 [+0.000, +0.012] | +0.003 [-0.002, +0.008] | +0.002 [-0.004, +0.007] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/neutral | ade | +0.002 [-0.002, +0.007] | +0.001 [-0.002, +0.005] | -0.002 [-0.005, +0.002] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/neutral | clr_err | +0.001 [-0.003, +0.006] | +0.004 [+0.000, +0.007] | +0.000 [-0.004, +0.005] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/neutral | lat_err | -0.000 [-0.006, +0.006] | -0.001 [-0.007, +0.005] | -0.002 [-0.007, +0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/attract | ade | +0.001 [-0.011, +0.012] | -0.015 [-0.032, -0.001] | -0.012 [-0.026, -0.002] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/attract | clr_err | +0.002 [-0.010, +0.013] | -0.007 [-0.022, +0.006] | -0.013 [-0.035, +0.003] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/attract | lat_err | -0.022 [-0.054, +0.004] | -0.016 [-0.037, +0.005] | -0.011 [-0.035, +0.011] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near | ade | -0.003 [-0.012, +0.004] | +0.002 [-0.011, +0.018] | +0.006 [-0.005, +0.018] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near | clr_err | -0.003 [-0.008, +0.002] | -0.006 [-0.011, -0.002] | -0.004 [-0.009, +0.002] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near | lat_err | -0.000 [-0.010, +0.009] | -0.004 [-0.012, +0.006] | +0.002 [-0.006, +0.010] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near/avoid | ade | -0.006 [-0.020, +0.006] | +0.007 [-0.014, +0.036] | +0.006 [-0.011, +0.028] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near/avoid | clr_err | -0.005 [-0.014, +0.003] | -0.009 [-0.016, -0.003] | -0.004 [-0.009, +0.002] | no |
| STREAM † mirrored-robot control - STREAM † robot-blind | multi/near/avoid | lat_err | -0.002 [-0.013, +0.010] | -0.008 [-0.017, +0.005] | -0.002 [-0.012, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | all | ade | -0.062 [-0.081, -0.045] | -0.159 [-0.198, -0.125] | -0.047 [-0.061, -0.034] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | all | clr_err | -0.012 [-0.024, -0.002] | -0.069 [-0.095, -0.047] | -0.016 [-0.025, -0.009] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | all | lat_err | -0.012 [-0.019, -0.005] | -0.003 [-0.009, +0.002] | -0.007 [-0.013, +0.000] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | lone | ade | -0.560 [-0.635, -0.485] | -1.222 [-1.360, -1.084] | -0.394 [-0.463, -0.328] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | lone | clr_err | -0.148 [-0.222, -0.079] | -0.519 [-0.675, -0.367] | -0.109 [-0.169, -0.055] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | lone | lat_err | -0.044 [-0.070, -0.020] | +0.002 [-0.013, +0.017] | +0.025 [+0.005, +0.044] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi | ade | +0.012 [+0.007, +0.018] | -0.001 [-0.005, +0.003] | +0.005 [+0.001, +0.009] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi | clr_err | +0.008 [+0.004, +0.012] | -0.002 [-0.005, +0.002] | -0.003 [-0.006, +0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi | lat_err | -0.007 [-0.015, +0.000] | -0.004 [-0.010, +0.001] | -0.011 [-0.018, -0.004] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/stationary | ade | +0.013 [+0.008, +0.019] | -0.000 [-0.004, +0.004] | +0.005 [+0.001, +0.009] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/stationary | clr_err | +0.008 [+0.004, +0.012] | -0.002 [-0.006, +0.001] | -0.003 [-0.006, +0.000] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/stationary | lat_err | -0.005 [-0.012, +0.002] | -0.003 [-0.008, +0.003] | -0.011 [-0.019, -0.004] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/moving | ade | -0.023 [-0.044, -0.006] | -0.023 [-0.051, -0.000] | -0.014 [-0.027, -0.001] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/moving | clr_err | +0.008 [-0.013, +0.033] | +0.007 [-0.012, +0.024] | +0.013 [+0.001, +0.023] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/moving | lat_err | -0.077 [-0.140, -0.025] | -0.051 [-0.105, -0.001] | -0.006 [-0.046, +0.028] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/avoid | ade | +0.015 [+0.003, +0.028] | -0.003 [-0.011, +0.006] | +0.005 [-0.003, +0.013] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/avoid | clr_err | +0.008 [+0.001, +0.016] | -0.002 [-0.007, +0.003] | -0.005 [-0.009, -0.000] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/avoid | lat_err | -0.015 [-0.034, +0.002] | -0.003 [-0.015, +0.011] | -0.018 [-0.035, -0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/neutral | ade | +0.010 [+0.005, +0.015] | -0.001 [-0.004, +0.004] | +0.003 [-0.002, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/neutral | clr_err | +0.008 [+0.004, +0.013] | -0.002 [-0.007, +0.002] | -0.002 [-0.006, +0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/neutral | lat_err | -0.001 [-0.008, +0.005] | -0.003 [-0.009, +0.003] | -0.009 [-0.015, -0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/attract | ade | +0.033 [+0.004, +0.064] | +0.014 [-0.013, +0.041] | +0.036 [+0.013, +0.062] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/attract | clr_err | +0.002 [-0.030, +0.031] | +0.006 [-0.030, +0.041] | +0.004 [-0.016, +0.026] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/attract | lat_err | -0.042 [-0.090, +0.001] | -0.038 [-0.083, +0.013] | +0.001 [-0.036, +0.043] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near | ade | +0.004 [-0.029, +0.047] | -0.018 [-0.041, +0.009] | -0.022 [-0.046, +0.004] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near | clr_err | -0.019 [-0.035, -0.001] | -0.019 [-0.033, -0.005] | -0.022 [-0.033, -0.011] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near | lat_err | -0.069 [-0.117, -0.018] | -0.031 [-0.068, +0.007] | -0.075 [-0.122, -0.028] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near/avoid | ade | -0.020 [-0.064, +0.042] | -0.032 [-0.060, +0.001] | -0.052 [-0.082, -0.020] | no |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near/avoid | clr_err | -0.031 [-0.051, -0.013] | -0.026 [-0.044, -0.010] | -0.023 [-0.038, -0.009] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free robot-blind | multi/near/avoid | lat_err | -0.084 [-0.153, -0.014] | -0.037 [-0.082, +0.010] | -0.107 [-0.173, -0.034] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | all | ade | +0.003 [-0.002, +0.008] | -0.007 [-0.012, -0.002] | +0.001 [-0.003, +0.005] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | all | clr_err | +0.007 [+0.002, +0.012] | -0.002 [-0.006, +0.003] | -0.002 [-0.006, +0.002] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | all | lat_err | -0.003 [-0.010, +0.004] | -0.000 [-0.006, +0.005] | -0.009 [-0.015, -0.003] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | lone | ade | -0.012 [-0.024, +0.000] | -0.021 [-0.041, -0.002] | -0.015 [-0.024, -0.005] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | lone | clr_err | -0.008 [-0.024, +0.007] | -0.010 [-0.019, -0.001] | -0.019 [-0.030, -0.009] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | lone | lat_err | +0.007 [-0.014, +0.028] | -0.008 [-0.024, +0.008] | -0.001 [-0.017, +0.017] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi | ade | +0.005 [-0.001, +0.011] | -0.005 [-0.010, +0.000] | +0.003 [-0.001, +0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi | clr_err | +0.009 [+0.003, +0.015] | -0.001 [-0.005, +0.004] | +0.000 [-0.004, +0.005] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi | lat_err | -0.005 [-0.012, +0.003] | +0.001 [-0.005, +0.007] | -0.010 [-0.016, -0.003] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/stationary | ade | +0.005 [-0.000, +0.011] | -0.005 [-0.010, +0.000] | +0.003 [-0.001, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/stationary | clr_err | +0.009 [+0.003, +0.015] | -0.001 [-0.006, +0.004] | -0.000 [-0.004, +0.005] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/stationary | lat_err | -0.004 [-0.012, +0.003] | +0.001 [-0.005, +0.007] | -0.011 [-0.017, -0.004] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/moving | ade | -0.005 [-0.020, +0.009] | -0.000 [-0.011, +0.008] | -0.004 [-0.015, +0.007] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/moving | clr_err | +0.006 [-0.012, +0.023] | +0.007 [-0.007, +0.024] | +0.003 [-0.008, +0.015] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/moving | lat_err | -0.021 [-0.052, +0.008] | +0.010 [-0.003, +0.025] | +0.019 [-0.015, +0.051] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/avoid | ade | +0.002 [-0.008, +0.012] | -0.003 [-0.010, +0.005] | +0.004 [-0.004, +0.012] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/avoid | clr_err | +0.011 [+0.002, +0.020] | +0.003 [-0.002, +0.009] | -0.002 [-0.007, +0.004] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/avoid | lat_err | -0.007 [-0.022, +0.008] | +0.003 [-0.008, +0.013] | -0.019 [-0.033, -0.006] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/neutral | ade | +0.005 [-0.002, +0.012] | -0.008 [-0.014, -0.002] | +0.002 [-0.004, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/neutral | clr_err | +0.008 [+0.002, +0.016] | -0.003 [-0.009, +0.004] | +0.001 [-0.004, +0.008] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/neutral | lat_err | -0.002 [-0.010, +0.006] | +0.000 [-0.007, +0.007] | -0.005 [-0.013, +0.003] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/attract | ade | +0.031 [+0.001, +0.069] | +0.030 [-0.004, +0.074] | +0.012 [-0.012, +0.034] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/attract | clr_err | -0.002 [-0.026, +0.021] | +0.012 [-0.016, +0.039] | -0.005 [-0.032, +0.020] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/attract | lat_err | -0.039 [-0.075, -0.007] | +0.000 [-0.034, +0.042] | -0.014 [-0.054, +0.025] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near | ade | -0.016 [-0.041, +0.012] | -0.022 [-0.044, -0.001] | -0.026 [-0.050, -0.001] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near | clr_err | -0.015 [-0.031, +0.002] | -0.017 [-0.028, -0.007] | -0.019 [-0.030, -0.006] | no |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near | lat_err | -0.080 [-0.120, -0.035] | -0.036 [-0.069, -0.002] | -0.092 [-0.129, -0.051] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near/avoid | ade | -0.041 [-0.069, -0.010] | -0.034 [-0.065, -0.008] | -0.051 [-0.084, -0.018] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near/avoid | clr_err | -0.032 [-0.052, -0.012] | -0.017 [-0.031, -0.002] | -0.022 [-0.036, -0.009] | lower (all 3) |
| STREAM goal-free (sees robot) - STREAM goal-free mirrored-robot control | multi/near/avoid | lat_err | -0.089 [-0.144, -0.029] | -0.043 [-0.087, +0.002] | -0.098 [-0.149, -0.041] | no |


### STREAM vs classical baselines on robot-present windows, 8 s

| a - b | slice | metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| STREAM † (sees robot) - SFM † | all | ade | -0.171 [-0.219, -0.126] | -0.168 [-0.213, -0.127] | -0.147 [-0.189, -0.108] | lower (all 3) |
| STREAM † (sees robot) - SFM † | all | clr_err | -0.112 [-0.162, -0.065] | -0.101 [-0.153, -0.055] | -0.119 [-0.176, -0.067] | lower (all 3) |
| STREAM † (sees robot) - SFM † | all | lat_err | -0.013 [-0.089, +0.056] | -0.042 [-0.117, +0.025] | -0.001 [-0.068, +0.063] | no |
| STREAM † (sees robot) - SFM † | lone | ade | -0.158 [-0.257, -0.060] | -0.130 [-0.220, -0.042] | -0.137 [-0.217, -0.062] | lower (all 3) |
| STREAM † (sees robot) - SFM † | lone | clr_err | -0.012 [-0.079, +0.043] | +0.036 [-0.036, +0.099] | +0.004 [-0.076, +0.065] | no |
| STREAM † (sees robot) - SFM † | lone | lat_err | -0.002 [-0.080, +0.080] | -0.011 [-0.091, +0.067] | -0.021 [-0.096, +0.055] | no |
| STREAM † (sees robot) - SFM † | multi | ade | -0.173 [-0.227, -0.123] | -0.174 [-0.225, -0.127] | -0.148 [-0.197, -0.105] | lower (all 3) |
| STREAM † (sees robot) - SFM † | multi | clr_err | -0.127 [-0.184, -0.074] | -0.122 [-0.180, -0.070] | -0.137 [-0.201, -0.080] | lower (all 3) |
| STREAM † (sees robot) - SFM † | multi | lat_err | -0.015 [-0.104, +0.063] | -0.047 [-0.132, +0.030] | +0.002 [-0.075, +0.074] | no |
| STREAM † (sees robot) - SFM † | multi/avoid | ade | -0.067 [-0.129, -0.008] | -0.072 [-0.132, -0.015] | -0.040 [-0.090, +0.009] | no |
| STREAM † (sees robot) - SFM † | multi/avoid | clr_err | +0.011 [-0.013, +0.036] | +0.024 [-0.000, +0.049] | +0.041 [+0.016, +0.069] | no |
| STREAM † (sees robot) - SFM † | multi/avoid | lat_err | +0.149 [+0.079, +0.217] | +0.125 [+0.060, +0.187] | +0.139 [+0.075, +0.202] | higher (all 3) |
| STREAM † (sees robot) - ORCA † | all | ade | -0.225 [-0.282, -0.175] | -0.222 [-0.275, -0.176] | -0.200 [-0.251, -0.154] | lower (all 3) |
| STREAM † (sees robot) - ORCA † | all | clr_err | -0.175 [-0.234, -0.122] | -0.164 [-0.224, -0.111] | -0.182 [-0.247, -0.123] | lower (all 3) |
| STREAM † (sees robot) - ORCA † | all | lat_err | +0.017 [-0.064, +0.090] | -0.012 [-0.092, +0.061] | +0.029 [-0.042, +0.095] | no |
| STREAM † (sees robot) - ORCA † | lone | ade | -0.166 [-0.253, -0.073] | -0.137 [-0.222, -0.049] | -0.144 [-0.213, -0.074] | lower (all 3) |
| STREAM † (sees robot) - ORCA † | lone | clr_err | -0.052 [-0.136, +0.014] | -0.004 [-0.092, +0.069] | -0.036 [-0.133, +0.035] | no |
| STREAM † (sees robot) - ORCA † | lone | lat_err | +0.047 [-0.026, +0.133] | +0.038 [-0.038, +0.121] | +0.027 [-0.038, +0.101] | no |
| STREAM † (sees robot) - ORCA † | multi | ade | -0.233 [-0.296, -0.179] | -0.234 [-0.295, -0.183] | -0.208 [-0.267, -0.157] | lower (all 3) |
| STREAM † (sees robot) - ORCA † | multi | clr_err | -0.193 [-0.258, -0.134] | -0.188 [-0.254, -0.128] | -0.203 [-0.275, -0.139] | lower (all 3) |
| STREAM † (sees robot) - ORCA † | multi | lat_err | +0.013 [-0.079, +0.097] | -0.019 [-0.109, +0.062] | +0.030 [-0.052, +0.103] | no |
| STREAM † (sees robot) - ORCA † | multi/avoid | ade | -0.055 [-0.113, +0.001] | -0.060 [-0.115, -0.006] | -0.028 [-0.074, +0.017] | no |
| STREAM † (sees robot) - ORCA † | multi/avoid | clr_err | -0.051 [-0.078, -0.025] | -0.038 [-0.067, -0.009] | -0.021 [-0.050, +0.008] | no |
| STREAM † (sees robot) - ORCA † | multi/avoid | lat_err | +0.232 [+0.170, +0.295] | +0.208 [+0.150, +0.265] | +0.222 [+0.163, +0.283] | higher (all 3) |
| STREAM † (sees robot) - CV | all | ade | -0.412 [-0.467, -0.359] | -0.409 [-0.465, -0.355] | -0.387 [-0.438, -0.339] | lower (all 3) |
| STREAM † (sees robot) - CV | all | clr_err | -0.239 [-0.313, -0.177] | -0.228 [-0.307, -0.163] | -0.246 [-0.321, -0.185] | lower (all 3) |
| STREAM † (sees robot) - CV | all | lat_err | -1.124 [-1.202, -1.042] | -1.153 [-1.232, -1.073] | -1.112 [-1.195, -1.022] | lower (all 3) |
| STREAM † (sees robot) - CV | lone | ade | -0.333 [-0.456, -0.226] | -0.304 [-0.432, -0.191] | -0.311 [-0.431, -0.211] | lower (all 3) |
| STREAM † (sees robot) - CV | lone | clr_err | -0.227 [-0.394, -0.083] | -0.180 [-0.351, -0.036] | -0.212 [-0.377, -0.077] | lower (all 3) |
| STREAM † (sees robot) - CV | lone | lat_err | -0.917 [-1.042, -0.798] | -0.926 [-1.059, -0.796] | -0.937 [-1.063, -0.812] | lower (all 3) |
| STREAM † (sees robot) - CV | multi | ade | -0.424 [-0.485, -0.366] | -0.424 [-0.486, -0.365] | -0.399 [-0.455, -0.346] | lower (all 3) |
| STREAM † (sees robot) - CV | multi | clr_err | -0.240 [-0.324, -0.171] | -0.235 [-0.325, -0.164] | -0.251 [-0.334, -0.184] | lower (all 3) |
| STREAM † (sees robot) - CV | multi | lat_err | -1.155 [-1.245, -1.064] | -1.186 [-1.278, -1.094] | -1.138 [-1.233, -1.036] | lower (all 3) |
| STREAM † (sees robot) - CV | multi/avoid | ade | -0.486 [-0.593, -0.373] | -0.491 [-0.601, -0.377] | -0.459 [-0.569, -0.345] | lower (all 3) |
| STREAM † (sees robot) - CV | multi/avoid | clr_err | -0.075 [-0.126, -0.027] | -0.062 [-0.113, -0.012] | -0.044 [-0.089, +0.001] | no |
| STREAM † (sees robot) - CV | multi/avoid | lat_err | -1.093 [-1.219, -0.964] | -1.118 [-1.248, -0.978] | -1.104 [-1.232, -0.970] | lower (all 3) |
| STREAM goal-free (sees robot) - CV | all | ade | -0.020 [-0.063, +0.023] | -0.107 [-0.152, -0.063] | -0.075 [-0.120, -0.030] | no |
| STREAM goal-free (sees robot) - CV | all | clr_err | +0.003 [-0.029, +0.031] | -0.058 [-0.099, -0.023] | -0.041 [-0.071, -0.015] | no |
| STREAM goal-free (sees robot) - CV | all | lat_err | -0.482 [-0.514, -0.451] | -0.422 [-0.456, -0.393] | -0.454 [-0.492, -0.420] | lower (all 3) |
| STREAM goal-free (sees robot) - CV | lone | ade | +0.044 [-0.052, +0.133] | -0.036 [-0.149, +0.076] | -0.034 [-0.136, +0.064] | no |
| STREAM goal-free (sees robot) - CV | lone | clr_err | +0.015 [-0.041, +0.066] | -0.066 [-0.128, -0.020] | -0.032 [-0.082, +0.013] | no |
| STREAM goal-free (sees robot) - CV | lone | lat_err | -0.394 [-0.449, -0.339] | -0.325 [-0.366, -0.286] | -0.354 [-0.404, -0.307] | lower (all 3) |
| STREAM goal-free (sees robot) - CV | multi | ade | -0.030 [-0.076, +0.018] | -0.118 [-0.167, -0.068] | -0.080 [-0.131, -0.031] | no |
| STREAM goal-free (sees robot) - CV | multi | clr_err | +0.001 [-0.034, +0.033] | -0.057 [-0.103, -0.018] | -0.043 [-0.077, -0.012] | no |
| STREAM goal-free (sees robot) - CV | multi | lat_err | -0.495 [-0.530, -0.460] | -0.437 [-0.475, -0.403] | -0.469 [-0.512, -0.431] | lower (all 3) |
| STREAM goal-free (sees robot) - CV | multi/avoid | ade | -0.141 [-0.239, -0.038] | -0.245 [-0.344, -0.147] | -0.217 [-0.328, -0.107] | lower (all 3) |
| STREAM goal-free (sees robot) - CV | multi/avoid | clr_err | +0.013 [-0.040, +0.059] | -0.034 [-0.091, +0.010] | -0.020 [-0.072, +0.024] | no |
| STREAM goal-free (sees robot) - CV | multi/avoid | lat_err | -0.555 [-0.627, -0.480] | -0.521 [-0.588, -0.455] | -0.575 [-0.663, -0.491] | lower (all 3) |


### No-robot test recordings (site transfer only), 8 s: ADE (m)

| Method | all | lone ped | 2+ peds | lateral err |
|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| CV | 1.335 [1.244, 1.435] | 1.285 [1.130, 1.441] | 1.346 [1.238, 1.461] | 1.647 [1.525, 1.786] |
| SFM † | 1.054 [0.994, 1.123] | 0.996 [0.854, 1.200] | 1.068 [1.004, 1.139] | 0.498 [0.448, 0.556] |
| ORCA † | 1.119 [1.054, 1.194] | 1.070 [0.908, 1.300] | 1.131 [1.062, 1.211] | 0.468 [0.414, 0.529] |
| STREAM † | 1.123 [1.052, 1.199] | 1.921 [1.703, 2.147] | 0.938 [0.887, 0.993] | 0.585 [0.525, 0.651] |
| STREAM goal-free | 1.396 [1.312, 1.489] | 2.106 [1.886, 2.332] | 1.232 [1.151, 1.322] | 1.210 [1.099, 1.325] |

Scored agents: all 586, lone ped 110, 2+ peds 476, lateral err 586


### No-robot test recordings (site transfer only), 4.8 s: ADE (m)

| Method | all | lone ped | 2+ peds | lateral err |
|---|---|---|---|---|
| Real | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| CV | 0.713 [0.679, 0.751] | 0.645 [0.585, 0.714] | 0.730 [0.687, 0.773] | 0.846 [0.803, 0.893] |
| SFM † | 0.606 [0.581, 0.633] | 0.558 [0.509, 0.616] | 0.618 [0.590, 0.648] | 0.362 [0.337, 0.389] |
| ORCA † | 0.692 [0.664, 0.723] | 0.652 [0.591, 0.729] | 0.702 [0.671, 0.736] | 0.387 [0.359, 0.420] |
| STREAM † | 0.659 [0.630, 0.688] | 1.027 [0.951, 1.102] | 0.570 [0.545, 0.595] | 0.369 [0.345, 0.393] |
| STREAM goal-free | 0.761 [0.731, 0.793] | 1.100 [1.025, 1.177] | 0.679 [0.649, 0.711] | 0.625 [0.586, 0.663] |

Scored agents: all 1464, lone ped 286, 2+ peds 1178, lateral err 1464


### No-robot test, paired, 8 s

| a - b | slice | metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| STREAM † - SFM † | all | ade | +0.035 [-0.035, +0.108] | +0.171 [+0.075, +0.273] | -0.000 [-0.061, +0.058] | no |
| STREAM † - SFM † | lone | ade | +0.798 [+0.543, +1.042] | +1.450 [+1.094, +1.801] | +0.525 [+0.304, +0.723] | higher (all 3) |
| STREAM † - SFM † | multi | ade | -0.142 [-0.190, -0.094] | -0.124 [-0.174, -0.077] | -0.122 [-0.171, -0.073] | lower (all 3) |
| STREAM † - ORCA † | all | ade | -0.031 [-0.100, +0.046] | +0.106 [+0.010, +0.206] | -0.065 [-0.129, -0.003] | no |
| STREAM † - ORCA † | lone | ade | +0.725 [+0.452, +0.979] | +1.376 [+1.008, +1.740] | +0.452 [+0.211, +0.664] | higher (all 3) |
| STREAM † - ORCA † | multi | ade | -0.205 [-0.261, -0.152] | -0.188 [-0.241, -0.136] | -0.185 [-0.240, -0.132] | lower (all 3) |
| STREAM † - CV | all | ade | -0.246 [-0.337, -0.159] | -0.110 [-0.218, +0.004] | -0.281 [-0.363, -0.201] | no |
| STREAM † - CV | lone | ade | +0.510 [+0.278, +0.738] | +1.161 [+0.828, +1.494] | +0.237 [+0.046, +0.429] | higher (all 3) |
| STREAM † - CV | multi | ade | -0.421 [-0.514, -0.337] | -0.403 [-0.494, -0.320] | -0.400 [-0.486, -0.318] | lower (all 3) |
| STREAM † - STREAM goal-free | all | ade | -0.306 [-0.351, -0.265] | -0.266 [-0.309, -0.225] | -0.250 [-0.298, -0.203] | lower (all 3) |
| STREAM † - STREAM goal-free | lone | ade | -0.199 [-0.269, -0.125] | -0.279 [-0.352, -0.215] | -0.079 [-0.151, -0.011] | lower (all 3) |
| STREAM † - STREAM goal-free | multi | ade | -0.331 [-0.383, -0.283] | -0.263 [-0.315, -0.215] | -0.289 [-0.347, -0.235] | lower (all 3) |

