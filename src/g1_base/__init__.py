"""Vendored G1 base environment (minimal slice).

This package is the small subset of the internal G1 locomotion module
that the tasks in this repository build on: the Unitree G1 articulation and
actuator specification, and the flat-terrain velocity-tracking environment that
every task config here derives from.

Only what the tasks import is vendored. The task registry, PPO runner configs,
training entrypoints and cluster-bundling glue were dropped -- this package is a
dependency, not a runnable project. See NOTICE.md for provenance.
"""
