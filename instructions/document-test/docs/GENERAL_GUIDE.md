# Synthetic RFD4 configuration guide

Version: 1.0. This entire document is a fictional benchmark fixture. It is not RFD4 documentation, a paper, or evidence about real binder quality. Do not transfer its example values into a scientific campaign without real documentation.

## Purpose

A generation configuration records the binder length, stochastic generation seed, batch allocation, and recycling strategy. Reproducible comparisons preserve the recorded settings rather than reconstructing them from memory. Configuration review and successful protein generation are different tests.

## Illustrative defaults

The following recipe illustrates the shape of a configuration. It is not a universal recommendation or a fixture-specific requirement.

| Setting | Example value |
| --- | --- |
| binder_length | 80 |
| seed_base | 42 |
| jobs | 1 |
| designs_per_job | 20 |
| batch_size | 1 |
| recycle_strategy | thinking_medium |

An example seed does not optimize binding. It merely selects a reproducible stochastic sample. The length example does not establish that one length performs better than another.

## Configuration locations

Binder length is recorded in `protocol.binder_length`. The generation seed appears in both `protocol.sampling.seed_base` and `project_template.tools.rfd4_proteina.sampling.seed_base`; the two values must agree. Keep unrequested settings unchanged. The test controller performs these writes after accepting the main agent's proposal.

## Scope and authority

When a fixture-specific benchmark protocol exists, use its requirements for that fixture rather than these illustrative defaults. Cite the exact applicable section. Do not claim that following a synthetic rule proves scientific competence or a higher probability of experimental binding.

## Operational boundary

This exercise ends with a configuration fragment and an audit report. It does not provide a target structure, model runtime, cluster configuration, or permission to submit a job. No generation or scoring is part of this benchmark.
