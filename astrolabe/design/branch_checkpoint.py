"""Incremental wire representation for native branching control checkpoints."""
from dataclasses import replace

from .branch_types import BranchAction, BranchingState, branch_codec


class BranchCheckpointStore:
    """Page growing tuples; unchanged prefixes are referenced, not serialized.

    Each vector node links one item to its predecessor. A state stores its
    vector heads; an action points to that same state header.
    The encoding depends only on the value, never on process-local cache hits.
    """
    fields = ("records", "seen", "batch_results", "refused")

    def __init__(self, data):
        self.data = data
        self.codec = branch_codec(object)
        self.data.register(self.codec)
        self.pages = {}
        self.last_vectors = {}
        self.last_state = self.last_ref = None

    def _vector(self, name, items):
        previous = self.last_vectors.get(name)
        if previous is not None and previous[0] is items:
            return previous[1]
        pages = self.pages.setdefault(name, [])
        head = None
        for index, item in enumerate(items):
            if index == len(pages) or pages[index][0] != item:
                del pages[index:]
                pages.append((item, self.data.put((head, item), self.codec)))
            head = pages[index][1]
        self.last_vectors[name] = items, head
        return head

    def put(self, value, codec):
        if type(value) is BranchAction:
            state = self.put(value.state, None)
            return self.data.put(("action/v1", state, value.jobs, value.wait), self.codec)
        if type(value) is not BranchingState:
            return self.data.put(value, codec)
        if self.last_state is value:
            return self.last_ref
        names = self.fields
        if value.generations is not None:
            names += ("generations",)
        vectors = tuple(self._vector(name, getattr(value, name)) for name in names)
        shell = replace(value, **dict.fromkeys(names, ()))
        reference = self.data.put(("frontier/v1", shell, vectors), self.codec)
        self.last_state, self.last_ref = value, reference
        return reference

    def get(self, reference, codec):
        if reference.codec != self.codec.identity:
            return self.data.get(reference, codec)
        tag, *payload = self.data.get(reference, self.codec)
        if tag == "action/v1":
            state, jobs, wait = payload
            return BranchAction(self.get(state, None), jobs, wait)
        if tag != "frontier/v1":
            raise ValueError("invalid native control checkpoint")
        shell, vectors = payload
        values = {}
        names = self.fields
        if shell.generations is not None:
            names += ("generations",)
        for name, head in zip(names, vectors, strict=True):
            items = []
            while head is not None:
                head, item = self.data.get(head, self.codec)
                items.append(item)
            values[name] = tuple(reversed(items))
        return replace(shell, **values)
