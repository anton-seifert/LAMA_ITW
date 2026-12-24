# Conti static reset and benchmark migration

24 December 2026 · MuJoCo 3.4.0 · nominal six-ball-joint model. No policy used.

## Choosing the reset

The old stop rule mixed angular and linear velocities and silently accepted
a moving robot after 500 ms. A fast apparent return to the same TCP position
can also hide oscillation. The new reset checks every physics step throughout
a **100 ms** quiet window after a coarse search. It requires TCP speed below
4 mm/s, each angular velocity component below 0.05 rad/s and each slide below
1 mm/s. Settling times out at 7 s. Fixed starts have one attempt. Random
starts have at most eight. No velocities are overwritten.

In the nominal and spring XMLs, the base sphere and first capsule share a
pivot. Excluding that pair removes a permanent 60 mm overlap. Setting
`solreflimit="0.002 1"` stabilizes the joint stops at a 1 ms timestep.
This is a numerical adjustment, not a measured material property.

Before touching the benchmark, each model was tested on all 16 corners of
{0, 4.6}⁴ N·m plus 32 uniform samples per upper bound (0.075, 0.1, 1.15,
4.6 N·m, NumPy default_rng reinitialized with seed 172957 for each group).
All 288 starts settled. Worst TCP drift over the next 100 ms under unchanged
torque was 0.647 mm nominal and 0.757 mm spring. Static equilibrium alone
does not imply robustness to disturbances. High torques produced unrealistic
folding, including a median nominal TCP height of −127 mm for the 1.15 N·m
group. The simulation operating limit is provisionally 0.1 N·m, with random
resets up to 0.075 N·m. Neither limit qualifies hardware operation.

The nominal and spring XML slider ranges now match the 0.1 N·m baseline.
To reproduce the higher-load diagnostic groups above, explicitly override
`max_control_torque_nm` to 4.6 in a temporary simulation config. The
actuator force ceiling stays at 4.6 N·m. For new suites the model identity
uses the XML hash after transmission overrides. This preserves the same
500 pairs and the same effective XML when only the viewer defaults change.
Existing source-based suites still require the matching original source hash.

At the random start limit of 0.075 N·m, all 32 independent commands per
model passed on the first attempt. The table shows simulated time, distance
from the base and vertical height at reset.

| Model | Settling time median / P95 | Median radius | Median height | Worst 100 ms drift |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 4.55 / 5.00 s | 574 mm | 428 mm | 0.642 mm |
| Spring | 3.19 / 3.68 s | 496 mm | 430 mm | 0.629 mm |

## Replaying the original 500 pairs

Keep `test_cases.json` for legacy policies. For this migration audit only,
apply the stored commands independently to the revised nominal XML at the
original 4.6 N·m range. Measure the TCP again under constant torque at every
physics step for 100 ms. Start and goal generation each settled 500/500
times. Maximum drift was 0.281 and 0.680 mm, respectively.

Reconstructed targets differed from stored coordinates by a median 92.3 mm,
P95 329 mm, maximum 389 mm. Only 107/500 were within 50 mm. 348 reconstructed
targets remained in the original geometric sector. None of the 500 start
vectors and only 248 target vectors fit the new 0.1 N·m range. This tests the
stored commands, not whether alternative commands could reach those points.

## New nominal benchmark

Generate a separate file with
`python -m robots.conti.test_set --seed 20261224 --workers 4 --output /tmp/conti-v2.json`.
Both endpoints must settle, drift at most 1 mm in 100 ms, and be more than
100 mm apart. The fixed version is `robots/conti/test_cases_v2.json`.

Each of five 18° polar bands contains 25 targets in each of four azimuth
quadrants. This tests direction and bending, including upright poses.
The original suite put 420/500 targets at 60–90° to vertical and had no
targets at radius 0.30–0.40 m. With the new torque range the sampled radii
are 0.498–0.600 m. The inner gap remains. Only 184/500 new targets lie in
the original geometric training sector. Treat this as a test of static
directional coverage with extrapolation. Use separate validation cases for model selection.

The training sampler also requires more than 0.50 m from start to target.
The evaluation reports the full score and these disjoint groups so that the
two effects are visible. A point inside the sector need not be reachable.

| Sampling group | Cases | Criterion |
| --- | ---: | --- |
| `training_geometry` | 130 | Inside the sector and more than 0.50 m from the start |
| `short_start_distance` | 54 | Inside the sector and at most 0.50 m from the start |
| `outside_sector` | 316 | Outside the sector, regardless of initial distance |

An independent second pass reproduced all 500 targets and starts. All
1,000 resets settled without warnings or floor contact. Maximum 100 ms
drift was 0.706 mm for starts and 0.702 mm for targets. Median / P95 simulated
settling time was 4.53 / 4.95 s for starts and 4.62 / 5.05 s for goals. This verifies
endpoints, not transitions, policy performance or hardware accuracy.

To recheck the saved starts and goals against the versioned baseline, run
the following from the repository root. This command never loads a policy.
The CSV keeps failed rows and records drift relative to the measured start
separately from error relative to the stored position.

```bash
python -m robots.conti.check_starts --cases robots/conti/test_cases_v2.json > /tmp/conti-endpoints.csv
```
