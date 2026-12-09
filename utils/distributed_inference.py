"""Lightweight cross-node scheduling for independent inference workers."""

from dataclasses import dataclass
from datetime import timedelta
import os
from typing import Iterator, Optional

import torch.distributed as dist


@dataclass(frozen=True)
class WorkerInfo:
    local_rank: int
    rank: int
    world_size: int

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def get_worker_info() -> WorkerInfo:
    """Read worker identity from an initialized group or torchrun's environment."""
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        return WorkerInfo(local_rank=local_rank, rank=rank, world_size=world_size)

    # Outside torchrun, WORLD_SIZE may belong to an outer cluster launcher rather
    # than this Python process. LOCAL_RANK is the reliable torchrun marker.
    if "LOCAL_RANK" not in os.environ:
        return WorkerInfo(local_rank=0, rank=0, world_size=1)

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ.get("RANK", local_rank))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"Invalid torchrun worker identity: rank={rank}, world_size={world_size}")
    return WorkerInfo(local_rank=local_rank, rank=rank, world_size=world_size)


class DynamicInferenceQueue:
    """Distribute independent item indices through an atomic TCPStore counter.

    The queue reuses torchrun's agent-owned TCPStore without creating a GPU
    process group. Rank 0 waits until every worker has flushed its result shard.
    """

    _NEXT_ITEM_KEY = "inference/next_item"
    _DONE_KEY_PREFIX = "inference/done/"

    def __init__(
        self,
        item_count: int,
        worker: Optional[WorkerInfo] = None,
        store=None,
    ) -> None:
        if item_count < 0:
            raise ValueError(f"item_count must be non-negative, got {item_count}")
        self.item_count = item_count
        self.worker = worker or get_worker_info()
        self._store = store
        self._finished = False
        self.claimed_count = 0

        if self.worker.distributed and self._store is None:
            self._store = self._create_store()

    def _create_store(self):
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        master_port = int(os.environ.get("MASTER_PORT", "29500"))
        timeout_seconds = int(os.environ.get("INFER_CONTROL_TIMEOUT_SECONDS", "7200"))
        if timeout_seconds <= 0:
            raise ValueError("INFER_CONTROL_TIMEOUT_SECONDS must be positive")

        # torchrun's agent already owns the server socket on MASTER_PORT and
        # keeps it alive for the worker lifetime. Every inference rank connects
        # as a client so no second, unreserved listening port is required.
        store = dist.TCPStore(
            host_name=master_addr,
            port=master_port,
            world_size=None,
            is_master=False,
            timeout=timedelta(seconds=timeout_seconds),
            wait_for_workers=False,
        )
        run_id = os.environ.get("TORCHELASTIC_RUN_ID", "default")
        restart_count = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
        return dist.PrefixStore(
            f"dynamic-inference/{run_id}/attempt-{restart_count}",
            store,
        )

    def iter_indices(self) -> Iterator[int]:
        if self._store is None:
            for item_index in range(self.item_count):
                self.claimed_count += 1
                yield item_index
            return

        while True:
            item_index = int(self._store.add(self._NEXT_ITEM_KEY, 1)) - 1
            if item_index >= self.item_count:
                return
            self.claimed_count += 1
            yield item_index

    def finish(self) -> None:
        """Publish shard completion; rank 0 waits before rebuilding results."""
        if self._finished:
            return
        self._finished = True
        if self._store is None:
            return

        self._store.set(f"{self._DONE_KEY_PREFIX}{self.worker.rank}", "1")
        if self.worker.rank == 0:
            done_keys = [
                f"{self._DONE_KEY_PREFIX}{rank}"
                for rank in range(self.worker.world_size)
            ]
            self._store.wait(done_keys)
