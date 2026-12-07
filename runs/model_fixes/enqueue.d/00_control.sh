# Control: wm_ft_nomap_s<k> (runs/walkability/ft.sh nomap: 6 more RFT epochs of ep_rft_tsg_s<k>, no change) = the
# matched "same extra fine-tuning" control of every mf_* fine-tune. Scorecard sims only.
for s in 1 2 3; do
  req 0${s}_sim_ctl "$SC sim --runs wm_ft_nomap --seeds $s && $SC score --only wm_ft_nomap"
done
