"""Run settings that reach deep into the layering and the router.

They are CLI flags (``controller.main``), recorded in the log header and forwarded to
a ``--timeout`` child like every other behaviour flag -- never environment variables,
which a log header cannot show -- and the controller installs them here once per run
with :func:`configure`.

Readers call :func:`current` when they need a value -- never at import time, so a
configured run and a library call (which gets the defaults) see the right settings.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

#: ``--cut-max-cuts`` default: a layer merge saves one layer whatever its size, but
#: each cut is a temporary patch (adder sweep: bigger merges cost timesteps
#: on vbe and modular and gain at most 1 on cdkm)
DEFAULT_CUT_MAX_CUTS = 1
#: ``--cut-rejoin-wait`` default: a temporary patch rides a joint measurement home if one
#: comes within this many layers of its home cell freeing, else merges home standalone
DEFAULT_CUT_REJOIN_WAIT = 2
#: ``--birth-min-distance`` default: a temporary patch is born at least this far from
#: its home and its op's other patches, so each corridor is long enough to kink
DEFAULT_BIRTH_MIN_DISTANCE = 5


@dataclass(frozen=True)
class Settings:
    """One run's settings; the defaults are the control arm's."""

    #: ``--cut-max-cuts``: a layer merge needing more cuts is refused; 0 = no cap
    cut_max_cuts: int = DEFAULT_CUT_MAX_CUTS
    #: ``--cut-rejoin-wait``
    cut_rejoin_wait: int = DEFAULT_CUT_REJOIN_WAIT
    #: ``--cut-max-degree``: a cut's newborn may take at most this many CZs in the merged
    #: layer (its hub's legs); 0 = no cap
    cut_max_degree: int = 0
    #: ``--cut-max-temporaries``: temporary patches alive at once; past it the merge
    #: that adds most to the peak is dropped and the merges re-run; None = no cap
    cut_max_temporaries: int | None = None
    #: ``--cut-max-life``: a temporary patch alive longer than this many layers drops
    #: its merge the same way; None = no cap
    cut_max_life: int | None = None
    #: ``--birth-min-distance``
    birth_min_distance: int = DEFAULT_BIRTH_MIN_DISTANCE
    #: ``--birth-free-room``: prefer birth cells with free neighbours in the last slice
    birth_free_room: bool = True
    #: ``--birth-orient``: choose a newborn patch's orientation by how its op grows
    birth_orient: bool = True
    #: ``--debug``: the layering's merge reasons and the router's cut/order narration
    debug: bool = False


_current = Settings()


def current() -> Settings:
    """The settings of the run in progress (the defaults outside a configured run)."""
    return _current


def configure(**changes) -> Settings:
    """Install this run's settings (unnamed fields keep their defaults); returns them."""
    global _current
    _current = replace(Settings(), **changes)
    return _current
