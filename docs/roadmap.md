# Proposal milestones

Week numbers follow the proposal; no calendar dates have been inferred.

## Week 6: Environment and baselines

- [ ] Define BST representation, state/action encodings, and episode rules.
- [ ] Implement Gymnasium placement and connection environment.
- [ ] Verify environment contracts and invalid-action behavior.
- [ ] Implement random baseline and sanity-case rendering.

## Week 7: Alpha

- [ ] Implement and inspect reward components.
- [ ] Train PPO on 3-node BSTs without obstacles.
- [ ] Save reproducible configurations, checkpoints, and reward curves.

## Week 8: Beta

- [ ] Extend to 3-5 nodes and introduce obstacles.
- [ ] Implement rule-based baseline with obstacle handling.
- [ ] Freeze held-out cases and collect evaluation metrics.

## Week 10: Final

- [ ] Evaluate all policies on shared cases and unseen obstacle configurations.
- [ ] Implement step-by-step visualization and comparison plots.
- [ ] Try 7-node cases if feasible; linked lists remain optional.
- [ ] Prepare final report and demo, including limitations and failed cases.
