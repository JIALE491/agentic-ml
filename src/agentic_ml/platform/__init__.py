"""The platform track's code: tooling around the runs, never inside them.

Nothing here is v1's code or in a freeze digest, so v1's digest and v2's frozen digests stay as
they are. It may import every layer but `cli` and `api.py`; those two may import it.
"""
