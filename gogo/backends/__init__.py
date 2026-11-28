"""DBE-P back-ends that live in gogo: its analytic segments (design/dbep-migration.md, step G0). gogo's core does not import this package;
back-ends are built in the scenario layer and handed to the core through `dbep`."""
from .analytic import GogoEnvironment, SegmentBackend, analytic_backend, chain_backend, gogo_environment

__all__ = ["GogoEnvironment", "SegmentBackend", "analytic_backend", "chain_backend", "gogo_environment"]
