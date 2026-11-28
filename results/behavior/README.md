# Behavior grid

Red = chaser, green = runner, grey = obstacles, dashed = arena edge; trails show the path so far.
Every row plays the same 4 starting positions (env seeds 2024..2027) and the same action-noise seed;
actions are sampled from the stochastic policy (the one NashConv scores). Each row is the training seed with the
median NashConv for that setting. Titles show cumulative chaser / runner return.

| Row | Run (median-NashConv seed) | NashConv |
|---|---|---|
| Clip 0.2, ent 0 | `src/runs/entropy_clip_tanh/config_007/seed_1/candidate` | 2.7 |
| Clip 0.2, ent 0.2 | `src/runs/entropy_clip_tanh/config_013/seed_1/candidate` | 47.8 |
| FSP (final) | `src/runs/fsp_tanh/config_000/seed_2/candidate` | 35.8 |
| KL penalty 0.01 | `src/runs/penalty_screen_tanh/config_001/seed_2/candidate` | 1.9 |
| W2 movement 5e-5 | `src/runs/penalty_screen_tanh/config_006/seed_1/candidate` | 10.8 |
