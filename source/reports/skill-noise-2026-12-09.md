# Does a veteran's track record deserve more weight? (skill vs noise test, 2026-12-09)

Question (Sameer): how to weigh a long-time scorer in a down year (Crosby) against a younger player (Will Smith),
without defaulting to veterans. Test: research/skill_noise.py. Weekly checkpoints in 2024-25 and 2025-26 (28,099
player-weeks, 859 skaters), target = rest-of-season fantasy pts/gm, fit on one season and test on the other.

| Signal | Already in the model? | Out-of-sample gain |
|---|---|---|
| Finishing luck (goals per shot vs his own 2-season rate) and assist rate | Yes: the 4-season blend already discounts it | none (MAE 0.2257 vs 0.2255) |
| Shot volume vs his past | Mostly | none beyond ice time |
| Ice time vs his past two seasons | Under-weighted | MAE -0.2% overall, -1.9% when minutes moved 7%+; close calls (gap < 0.3) picked right 63.9% vs 63.4% |

Players whose minutes dropped 2%+ finished ~0.04 pts/gm below the old model; up 7-15%, ~0.04 above.
Applied: ice-time trend added to the learned stack (fmodel/stack.py toi_trend), refit on both seasons.
Effect today: Crosby 1.81 -> 1.82 (minutes flat), Will Smith 1.46 -> 1.51 (season minutes up 3%; last 5 games are down, which the term does not see).
