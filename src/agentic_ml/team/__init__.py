"""v2: v1 with a separate data auditor in front (the charter's Phase 2; docs/adr/0110).

The auditor never sees a model's score: it is served only v1's audit tools. The harness drops the
columns it flags before v1's agent sees the data, so the agent can't keep them. v1's code is
untouched: everything here is v2's own.
"""
