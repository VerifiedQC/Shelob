"""Checks and readers over completed schedules (run after routing, never during it).

``validate_routed`` (the absolute post-route validator), ``schedule_doc`` (raw-document
loader and round-trip), ``flow_order`` / ``frame_contract`` (Pauli-flow order and frame
checks), ``verify_zx`` / ``verify_tqec`` (schedule -> ZX and external tqec verification).
"""
