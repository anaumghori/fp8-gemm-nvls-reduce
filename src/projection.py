import weakref
import torch
import torch.distributed as dist

from config import ProjectionConfig
from runtime import NvlsFusedProjection


class FusedProjection(torch.nn.Module):
    def __init__(
        self,
        config: ProjectionConfig | None = None,
        *,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self.runtime = NvlsFusedProjection(config or ProjectionConfig(), group=group)

    @classmethod
    def for_problem(
        cls,
        m: int,
        n: int,
        k_shard: int,
        *,
        num_ranks: int = 2,
        reduction_payload: str = "fp32",
        reduction_mode: str | None = None,
        group: dist.ProcessGroup | None = None,
    ) -> "FusedProjection":
        config = ProjectionConfig.for_problem(
            m,
            n,
            k_shard,
            num_ranks=num_ranks,
            reduction_payload=reduction_payload,
            reduction_mode=reduction_mode,
        )
        return cls(config, group=group)

    def prepare(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        row_limit: int | None = None,
        *,
        max_m: int | None = None,
    ) -> None:
        self.runtime.prepare(a, b, scale_a, scale_b, row_limit=row_limit, max_m=max_m)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        row_limit: int | None = None,
    ) -> torch.Tensor:
        return self.runtime.run(
            a, b, scale_a, scale_b, out=out, row_limit=row_limit
        )

    def close(self) -> None:
        self.runtime.close()

    def __enter__(self) -> "FusedProjection":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()


class CapturedProjection:
    def __init__(
        self,
        projection: FusedProjection,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        row_limit: int | None = None,
        *,
        max_m: int | None = None,
        out: torch.Tensor | None = None,
    ) -> None:
        projection.prepare(
            a, b, scale_a, scale_b, row_limit=row_limit, max_m=max_m
        )
        self._projection = projection
        self._args = (a, b, scale_a, scale_b, out)
        self._graph = torch.cuda.CUDAGraph()
        capture_error = None
        try:
            with torch.cuda.graph(self._graph):
                self._output = projection(
                    a, b, scale_a, scale_b, out=out, row_limit=row_limit
                )
        except BaseException as error:
            capture_error = error
        projection.runtime._agree_on_capture(capture_error)
        if capture_error is not None:
            raise capture_error
        projection.runtime._register_capture()
        self._finalizer = weakref.finalize(
            self, projection.runtime._unregister_capture
        )

    @property
    def output(self) -> torch.Tensor:
        if self._output is None:
            raise RuntimeError("this captured projection has been closed")
        return self._output

    def replay(self) -> torch.Tensor:
        if self._graph is None:
            raise RuntimeError("this captured projection has been closed")
        with self._projection.runtime.replay_guard():
            self._graph.replay()
        return self._output

    def close(self) -> None:
        self._finalizer()
        if self._graph is not None:
            self._graph.reset()
            self._graph = None
        self._output = None
        self._args = ()
        self._projection = None

    def __enter__(self) -> "CapturedProjection":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()
