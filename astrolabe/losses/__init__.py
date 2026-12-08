import importlib
import importlib.util
import pkgutil
from pathlib import Path
import logging
import sys

from .utils import DuplicateLossRegistrationError


current_dir = Path(__file__).parent
for module_info in pkgutil.iter_modules([str(current_dir)]):
    if module_info.name not in ["__init__", "base", "utils"]:
        try:
            logging.debug("Importing loss module: %s", module_info.name)
            importlib.import_module(f".{module_info.name}", package=__name__)
        except DuplicateLossRegistrationError:
            # A conflicting name is not an unavailable optional dependency.
            raise
        except ImportError as error:
            # Only an absent third-party package is optional. Internal imports,
            # missing symbols and broken installed dependencies must fail loudly.
            dependency = (error.name or "").partition(".")[0]
            if (not dependency or dependency == "astrolabe"
                    or dependency in sys.stdlib_module_names
                    or importlib.util.find_spec(dependency) is not None):
                raise
            logging.debug("Skipping loss module %s: %s", module_info.name, error)
