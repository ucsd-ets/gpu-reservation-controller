"""A pod no node of its GPU class could hold, even empty.

Guard 1a used to drop a pod whenever the scheduler named a shortage of anything
but GPUs.  That shortage is always on some *other* node -- the class's own are
rejected on our taint before their resources are weighed -- so it dropped pods
that would have run, and only by accident a pod asking for more cpu than any
node has.  The second kind has to be caught where the answer is: on the class's
nodes.  Granted a lease, it would be charged for nothing, and once stuck under
it would trip guard 3 and pause on-demand admission for the whole class.

Layers, none touching a real cluster or the app:

- ``k8s_client.get_pod_requests`` and
  ``snapshot_node_gpu_inventory(sizes_out=)`` -- the two sides compared.
- ``controller.most_if_none_fits`` -- pure.
- ``main._preflight_ondemand_candidate`` -- the hold and its ``ExceedsNodeSize``
  Event.
- ``main._run_queue_tick`` and ``_seed_node_feasibility`` over the real node
  snapshot -- both carry the sizes to the preflight.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D

import pytest

from app import k8s_client
from app.controller import TOLERATION_KEY, ControllerState, most_if_none_fits
from app.k8s_client import (
    EXCEEDS_NODE_SIZE_REASON,
    NO_MATCHING_NODE_REASON,
    get_pod_cpu_memory_requests,
    get_pod_requests,
)

from tests.conftest import GPU_CLASS_ID, GPU_CLASS_LABEL, kv_fields, make_config
from tests.test_k8s_capacity import _node, _taint
from tests.test_node_placement import (
    HOST,
    _candidate,
    _EventRecorder,
    _FakeCoreV1,
    _LeaseRecorder,
    _main_module,
    _pod,
    _preflight,
    _state,
)

GI = 2**30


def _sized_pod(node_selector=None, **requests):
    """A one-GPU pod also requesting *requests* (``ephemeral_storage="1Ti"``)."""
    pod = _pod(node_selector=node_selector)
    pod.spec.containers[0].resources.requests.update(
        {name.replace("_", "-"): qty for name, qty in requests.items()}
    )
    return pod


def _sized_state(h1=None, h2=None):
    """``_state()`` with h1 a 32-core node and h2 a 64-core one, or as given."""
    state = _state(h1_free=4, h2_free=4)
    state.node_sizes = {
        "h1": h1 if h1 is not None else {"cpu": D(32), "memory": D(512 * GI)},
        "h2": h2 if h2 is not None else {"cpu": D(64), "memory": D(256 * GI)},
    }
    return state


# ---------------------------------------------------------------------------
# The two sides compared
# ---------------------------------------------------------------------------


def test_pod_requests_cover_every_resource():
    pod = _sized_pod(cpu="40", ephemeral_storage="1Ti")
    pod.spec.containers[0].resources.limits = {"example.com/nic": "2"}
    assert get_pod_requests(pod) == {
        "nvidia.com/gpu": D(1), "cpu": D(40), "ephemeral-storage": D(1024 * GI),
        "example.com/nic": D(2),  # a limit stands in for the unset request
    }
    # The per-GPU limits still bound cpu and memory alone.
    assert get_pod_cpu_memory_requests(pod) == {"cpu": D(40)}


def test_the_inventory_fills_sizes_for_the_nodes_it_counts(monkeypatch):
    ours = [_taint(TOLERATION_KEY, GPU_CLASS_LABEL)]
    allocatable = {"nvidia.com/gpu": "4", "cpu": "63770m", "memory": "263842940Ki"}
    nodes = [
        _node("h1", taints=ours, allocatable=allocatable),
        _node("h2", taints=ours, allocatable={"nvidia.com/gpu": "4", "cpu": "lots"}),
        _node("h3", taints=ours, allocatable=allocatable, unschedulable=True),
        _node("general", allocatable=allocatable),
    ]
    monkeypatch.setattr(k8s_client, "_core_v1", _FakeCoreV1(nodes))
    sizes: dict = {}
    inventory = asyncio.run(
        k8s_client.snapshot_node_gpu_inventory(TOLERATION_KEY, sizes_out=sizes)
    )
    # GPUs are the inventory's own; a value that does not parse is not a size.
    assert inventory == {GPU_CLASS_LABEL: {"h1": 4, "h2": 4}}
    assert sizes == {"h1": {"cpu": D("63.77"), "memory": D(263842940 * 1024)}, "h2": {}}


class TestMostIfNoneFits:
    SIZES = {
        "small": {"cpu": D(32), "memory": D(512)},
        "large": {"cpu": D(64), "memory": D(256)},
    }

    @pytest.mark.parametrize("requests,nodes,expected", [
        pytest.param({"cpu": D(64)}, ("small", "large"), None, id="one holds it exactly"),
        pytest.param({}, ("small", "large"), None, id="nothing requested"),
        pytest.param({"cpu": D(65)}, ("small", "large"), {"cpu": D(64)}, id="none does"),
        pytest.param({"cpu": D(40)}, ("small",), {"cpu": D(32)}, id="only the nodes given"),
        pytest.param(
            {"cpu": D(48), "memory": D(500)}, ("small", "large"),
            {"cpu": D(64), "memory": D(512)}, id="each lacks something",
        ),
        pytest.param({"cpu": D(65)}, ("small", "unseen"), None, id="a node of unknown size"),
        pytest.param({"cpu": D(65)}, (), None, id="no nodes"),
        pytest.param({"example.com/nic": D(1)}, ("small",), None, id="a resource not reported"),
        pytest.param(
            {"cpu": D(65), "example.com/nic": D(1)}, ("small", "large"), {"cpu": D(64)},
            id="only what is known is reported",
        ),
    ])
    def test_cases(self, requests, nodes, expected):
        assert most_if_none_fits(requests, nodes, self.SIZES) == expected


# ---------------------------------------------------------------------------
# main._preflight_ondemand_candidate
# ---------------------------------------------------------------------------


class TestPreflight:
    def test_a_pod_no_class_node_could_hold_is_held_and_told(self, monkeypatch, caplog):
        with caplog.at_level(logging.INFO, logger="app.main"):
            m, status, ask, candidate, rec = _preflight(
                monkeypatch, _sized_state(), _sized_pod(cpu="200", memory="64Gi")
            )
        assert status == m._PREFLIGHT_RETRY and ask is None
        # The jittered 2-5 min retry: waiting is on a person, or on a node.
        assert candidate.next_attempt_at >= datetime.now(timezone.utc) + timedelta(seconds=100)
        assert rec.reasons == [EXCEEDS_NODE_SIZE_REASON]
        # Only what is over is named: 64Gi fits.
        assert rec.calls[0]["message"].startswith(
            "This pod requests 200 CPUs, more than any one schedulable node of GPU "
            "class h100 has (at most 64 CPUs), so it could not start there"
        )
        held = [kv_fields(r.getMessage()) for r in caplog.records
                if "ondemand.candidate_held" in r.getMessage()]
        assert [(h["guard"], h["reason"], h["nodes"], h["detail"]) for h in held] == [
            ("1", "exceeds_node_size", "2", "requests 200 CPUs; nodes have at most 64 CPUs"),
        ]

    def test_a_pod_one_class_node_could_hold_proceeds(self, monkeypatch):
        m, status, ask, _c, rec = _preflight(
            monkeypatch, _sized_state(), _sized_pod(cpu="64", memory="256Gi")
        )
        assert status == m._PREFLIGHT_READY and ask is not None
        assert rec.calls == []

    def test_enough_of_each_but_on_different_nodes_says_so(self, monkeypatch):
        _m, _s, _a, _c, rec = _preflight(
            monkeypatch, _sized_state(), _sized_pod(cpu="48", memory="500Gi")
        )
        message = rec.calls[0]["message"]
        assert "requests 48 CPUs and 500Gi of memory, more than any one" in message
        assert "(at most 64 CPUs and 512Gi of memory, on different nodes)" in message

    def test_a_kubelets_memory_figure_is_told_in_whole_gib(self, monkeypatch):
        size = {"cpu": D(64), "memory": D(263842940 * 1024)}
        _m, _s, _a, _c, rec = _preflight(
            monkeypatch, _sized_state(size, size), _sized_pod(memory="300Gi")
        )
        assert "requests 300Gi of memory" in rec.calls[0]["message"]
        assert "(at most 251Gi of memory)" in rec.calls[0]["message"]

    def test_any_resource_the_nodes_report_counts(self, monkeypatch):
        size = {"cpu": D(64), "ephemeral-storage": D(500 * GI)}
        _m, _s, _a, _c, rec = _preflight(
            monkeypatch, _sized_state(size, size), _sized_pod(ephemeral_storage="2Ti")
        )
        assert "requests 2Ti of ephemeral-storage" in rec.calls[0]["message"]

    def test_only_the_nodes_its_placement_allows_count(self, monkeypatch):
        # h2 could hold it, but the pod is pinned to h1.
        _m, _s, _a, _c, rec = _preflight(
            monkeypatch, _sized_state(), _sized_pod({HOST: "h1"}, cpu="40")
        )
        assert rec.reasons == [EXCEEDS_NODE_SIZE_REASON]
        assert (
            "GPU class h100 that its node selector kubernetes.io/hostname=h1 allows "
            "has (at most 32 CPUs)"
        ) in rec.calls[0]["message"]

    def test_a_pod_allowing_no_node_is_told_that_first(self, monkeypatch):
        _m, _s, _a, _c, rec = _preflight(
            monkeypatch, _sized_state(), _sized_pod({HOST: "gone"}, cpu="200")
        )
        assert rec.reasons == [NO_MATCHING_NODE_REASON]

    def test_it_is_told_before_a_class_wide_pause(self, monkeypatch):
        state = _sized_state()
        state.stuck_holder_gpu_classes = {GPU_CLASS_LABEL}
        _m, _s, _a, _c, rec = _preflight(monkeypatch, state, _sized_pod(cpu="200"))
        assert rec.reasons == [EXCEEDS_NODE_SIZE_REASON]

    def test_the_event_can_be_turned_off_without_releasing_the_hold(self, monkeypatch):
        m, status, _a, _c, rec = _preflight(
            monkeypatch, _sized_state(), _sized_pod(cpu="200"),
            config=make_config(pod_problem_event_enabled=False),
        )
        assert status == m._PREFLIGHT_RETRY
        assert rec.calls == []

    @pytest.mark.parametrize("sizes", [{}, {"h2": {}}, {"h1": {"cpu": D(32)}}])
    def test_unknown_sizes_never_hold(self, monkeypatch, sizes):
        state = _sized_state()
        state.node_sizes = sizes
        m, status, _a, _c, rec = _preflight(monkeypatch, state, _sized_pod(cpu="200"))
        assert status == m._PREFLIGHT_READY
        assert rec.calls == []


# ---------------------------------------------------------------------------
# Over the real node snapshot
# ---------------------------------------------------------------------------


def _class_node(name, cpu, **kw):
    node = _node(
        name, taints=[_taint(TOLERATION_KEY, GPU_CLASS_LABEL)],
        allocatable={"nvidia.com/gpu": "4", "cpu": cpu, "memory": "256Gi"}, **kw,
    )
    node.metadata.labels = {HOST: name}
    return node


class TestThroughTheSnapshot:
    def _setup(self, monkeypatch, nodes, pod):
        m = _main_module(monkeypatch)
        cluster = _FakeCoreV1(nodes=nodes)
        rec = _EventRecorder()

        async def fake_read_pod(name, namespace):
            return pod

        async def _no_event(*_a, **_kw):
            return None

        monkeypatch.setattr(k8s_client, "_core_v1", cluster)
        monkeypatch.setattr(m, "read_pod", fake_read_pod)
        monkeypatch.setattr(m, "emit_pending_pod_event", rec)
        monkeypatch.setattr(m, "emit_lease_denied_event", _no_event)
        state = ControllerState()
        state.gpu_class_ids = {GPU_CLASS_LABEL: GPU_CLASS_ID}
        state.gpu_class_labels = {GPU_CLASS_ID: GPU_CLASS_LABEL}
        state.ondemand_candidates["uid-1"] = _candidate()
        return m, cluster, state, rec, _LeaseRecorder()

    def test_no_lease_is_asked_for_until_a_big_enough_node_is_back(self, monkeypatch):
        """The whole of what the old rule got wrong, on one cluster: the shortage
        the scheduler names is the small node's, and is never what decides."""
        nodes = [_class_node("h1", "32"), _class_node("h2", "64", unschedulable=True)]
        pod = _sized_pod(cpu="40")
        pod.status.conditions[0].message = (
            "0/3 nodes are available: 1 Insufficient cpu, 1 Insufficient "
            "nvidia.com/gpu, 1 node(s) had untolerated taint(s), 1 node(s) were "
            "unschedulable."
        )
        m, cluster, state, rec, client = self._setup(monkeypatch, nodes, pod)
        config = make_config(ondemand_lease_enabled=True, ondemand_delegate_admission=False)

        asyncio.run(m._run_queue_tick(state, client, config))
        assert client.requests == []
        assert rec.reasons == [EXCEEDS_NODE_SIZE_REASON]
        assert "uid-1" in state.ondemand_candidates  # held, not dropped

        cluster._nodes[1].spec.unschedulable = False
        state.ondemand_candidates["uid-1"].next_attempt_at = datetime.now(timezone.utc)
        asyncio.run(m._run_queue_tick(state, client, config))
        assert len(client.requests) == 1

    def test_the_startup_seed_carries_the_sizes_too(self, monkeypatch):
        # The pod watch replays every pending pod before the first tick.
        m, _cluster, state, _rec, _client = self._setup(
            monkeypatch, [_class_node("h1", "32")], _sized_pod(cpu="40"),
        )
        asyncio.run(m._seed_node_feasibility(state, make_config()))
        assert state.node_sizes == {"h1": {"cpu": D(32), "memory": D(256 * GI)}}

    def test_a_failed_snapshot_keeps_the_sizes(self, monkeypatch):
        m, cluster, state, _rec, client = self._setup(
            monkeypatch, [_class_node("h1", "32")], _sized_pod(cpu="4"),
        )
        config = make_config(ondemand_lease_enabled=True, ondemand_delegate_admission=False)
        asyncio.run(m._run_queue_tick(state, client, config))
        before = state.node_sizes

        def _boom():
            raise RuntimeError("node LIST failed")

        cluster.list_node = _boom
        asyncio.run(m._run_queue_tick(state, client, config))
        assert state.node_sizes == before != {}
