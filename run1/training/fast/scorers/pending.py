"""Model outputs on their way from the card to host memory: enqueued, not waited for.

A forward pass in torch only queues work on the card; what makes the caller wait is reading a value back
(``.cpu()``, ``.tolist()``). ``Pending`` starts that read as a copy into page-locked host memory and marks
the place in the card's queue, so the trainer's main thread can go on stepping rollouts and learning passes
and pick the values up once ``ready()`` says the card has passed the mark. ``numpy()`` waits if it has not.

On the CPU (the tests) there is nothing to wait for and the values are simply kept.
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Sequence


class Pending:
    def __init__(self, tensor):
        import torch
        tensor = tensor.detach()
        if tensor.is_cuda:
            self._host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            self._host.copy_(tensor, non_blocking=True)
            self._event = torch.cuda.Event()
            self._event.record(torch.cuda.current_stream(tensor.device))
        else:
            self._host, self._event = tensor.clone(), None

    def ready(self) -> bool:
        return self._event is None or bool(self._event.query())

    def numpy(self):
        """The values, waiting for the card if it has not reached them yet."""
        if self._event is not None:
            self._event.synchronize()
            self._event = None
        return self._host.numpy()


class Ticket:
    """Several Pending values behind one ``ready()`` / ``result()``. ``finish(arrays)`` turns the host
    arrays (one per Pending, in order) into what the caller is owed; it runs once."""

    def __init__(self, parts: Sequence[Pending], finish: Callable):
        self._parts, self._finish = list(parts), finish
        self._done, self._value = False, None
        self.wait_seconds = 0.0

    def ready(self) -> bool:
        return self._done or all(part.ready() for part in self._parts)

    def result(self):
        if not self._done:
            started = time.perf_counter()
            arrays = [part.numpy() for part in self._parts]
            self.wait_seconds = time.perf_counter() - started
            self._value, self._done = self._finish(arrays), True
            self._parts, self._finish = [], None
        return self._value


class Mapped:
    """A ticket whose result is ``function`` of another ticket's result."""

    def __init__(self, ticket, function: Callable):
        self._ticket, self._function = ticket, function
        self._done, self._value = False, None

    @property
    def wait_seconds(self) -> float:
        return self._ticket.wait_seconds

    def ready(self) -> bool:
        return self._done or self._ticket.ready()

    def result(self):
        if not self._done:
            self._value, self._done = self._function(self._ticket.result()), True
        return self._value


class Done:
    """A value that never had to wait (a scorer that is not there, or an empty batch)."""
    wait_seconds = 0.0

    def __init__(self, value=None):
        self._value = value

    def ready(self) -> bool:
        return True

    def result(self):
        return self._value


def all_ready(*tickets: Optional[object]) -> bool:
    return all(ticket is None or ticket.ready() for ticket in tickets)
