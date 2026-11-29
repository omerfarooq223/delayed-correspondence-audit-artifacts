# Frozen synthetic step-size sensitivity

This bounded development follow-up was proposed after inspecting the SHD step-size sensitivity. Its outcomes do not supply independent confirmation of a hypothesis chosen before the earlier experiments. Freeze this protocol and runner before evaluating the new outcomes.

Use 32 fresh generator seeds 33101 through 33132, one state per seed after the existing 64-example tagged warmup at step 0.2. Reuse the P3D predictive-axis, radius-2, size-2 uniform-clock construction and both coupled teaching laws. Keep teaching counts and features, initial weights, future targets and pending feedback identical across step sizes. Draw 144 future examples with the existing future teacher. The first 16 form pending feedback. Score the remaining 128 predictions.

Change only the initial assignment update step over 0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2 and 4.0. Warmup and subsequent anonymous updates remain at 0.2. Report frozen forks (no later updates) and continued forks (seven later updates), with early predictions 1-32 and late predictions 97-128. This isolates sensitivity to the initial update. It does not sweep the SHD optimizer or the step size of an entire online trajectory.

Primary measurements are signed anonymous-minus-tagged future log loss, using both sampled targets and known future probabilities. Report every step and law, paired seed means, seed t intervals and signs. Report squared parameter distance and the local Taylor coefficients for teacher-expected frozen loss. Squared distance is exactly quadratic in the initial step. Signed loss generally has a linear term and a quadratic term. Fit no exponent and assume no monotonic harm.

As an algebraic check, verify squared distance divided by step squared agrees with the complete-score difference squared within 1e-12 absolute error for every nonzero step. At zero step require all contrasts below 1e-12. Report mean absolute Taylor residual at steps 0.025, 0.05 and 0.1, without optimizing a fit on outcomes. A mean signed magnitude of 0.002 nats, with the same sign in 24/32 seeds, is only a descriptive scale marker using the existing synthetic task's magnitude scale. It is not a publication decision or evidence of universal scaling.

Stop after these 640 state-law-step evaluations and one deterministic reproduction. Stop and report any nonfinite value or failed algebraic check. Do not access SHD or any protected partition, add parameter combinations, or tune after outcomes.
