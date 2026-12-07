# Lone-agent test (D2): walking agents simulated alone (sets ethucy_lone, steps_lone), baselines + references.
req 05_lone_base "$SC sim --set ethucy_lone,steps_lone --runs ep_rft_tsg,ep_tsg_pre4,ep_rft_ts,wm_ft_nomap,cv,sfm,orca && $SC score --set ethucy_lone,steps_lone"
