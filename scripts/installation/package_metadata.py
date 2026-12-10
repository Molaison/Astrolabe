"""PEP 508/425 parsing before the requested environment has been installed."""
from importlib.util import find_spec

if find_spec("packaging") is not None:
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
else:
    # The documented fresh-checkout prerequisite is Python with pip. Do not
    # install into that interpreter or fetch an unpinned bootstrap dependency.
    try:
        from pip._vendor.packaging.markers import default_environment
        from pip._vendor.packaging.requirements import Requirement
        from pip._vendor.packaging.tags import compatible_tags, cpython_tags
        from pip._vendor.packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
    except ImportError as exc:
        raise RuntimeError("Cached setup requires Python with packaging or a compatible pip") from exc
