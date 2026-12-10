"""Post-evaluation structure hooks."""

from collections.abc import Mapping


def configured_rosetta_hook(hooks):
    """Explicit hook selection only. Legacy implicit BindCraft preparation is separate."""
    if not isinstance(hooks, Mapping):
        return None
    minimize, repack = hooks.get("rosetta_minimize"), hooks.get("rosetta_repack")
    if isinstance(minimize, Mapping) and minimize and isinstance(repack, Mapping) and repack:
        if (minimize.get("enabled") or repack.get("enabled")) and minimize != repack:
            raise ValueError("Conflicting post_eval_hooks.rosetta_minimize and rosetta_repack; keep one definition.")
    hook = minimize or repack
    if hook in (None, {}, "null", "None"):
        return None
    if not isinstance(hook, Mapping):
        raise ValueError("post_eval_hooks.rosetta_minimize must be a mapping.")
    return hook if hook.get("enabled", False) else None
