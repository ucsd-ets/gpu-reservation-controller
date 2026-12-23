"""Per-GPU cpu / memory limits declared on a GPU class's nodes.

A node may say how much cpu and memory a pod may request per GPU it requests,
as a ``galends/max-cpu-per-gpu`` / ``galends/max-memory-per-gpu`` label or
annotation.  A class enforces the strictest value any of its nodes declares,
and a pod requesting more than its GPUs allow is refused admission on every
path.  Covered here, bottom up:

- ``k8s_client.get_node_per_gpu_limits`` and ``get_pod_cpu_memory_requests`` --
  reading the node keys, and summing a pod's requests as kube-scheduler does;
- ``snapshot_node_gpu_inventory(limits_out=)`` -- every node of a class,
  including the ones out of service;
- the pure arithmetic in ``controller`` and ``ControllerState.install_per_gpu_limits``;
- ``main._refresh_per_gpu_limits`` -- what is logged, and only on change;
- refusal at routing, in JIT preflight, and in ``_try_apply_toleration``
  (including the JIT grant's compensating cancel);
- the queue tick and the startup seed taking the node LIST whatever the
  on-demand flag.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app import k8s_client
from app.controller import (
    TOLERATION_KEY,
    ControllerState,
    LimitExcess,
    OnDemandCandidate,
    QueueEntry,
    format_quantity,
    per_gpu_limit_excess,
    per_gpu_limits_agree,
    strictest_per_gpu_limits,
)
from app.k8s_client import (
    EXCEEDS_PER_GPU_LIMIT_REASON,
    MAX_CPU_PER_GPU,
    MAX_MEMORY_PER_GPU,
    get_node_per_gpu_limits,
    get_pod_cpu_memory_requests,
)
from app.reservation_client import LeaseAttempt
from app.schemas import OnDemandAdmissionCandidate

from tests.conftest import (
    GPU_CLASS_ID,
    GPU_CLASS_LABEL,
    GROUP_NAME,
    OTHER_CLASS_LABEL,
    USERNAME,
    kv_fields,
    make_config,
    reservation,
)

GI = 2**30
D = Decimal
MIN_RUNTIME = "galends/minimum-runtime-seconds"
USAGE_GROUP = "galends/usage-group"


def _main_module(monkeypatch):
    monkeypatch.setenv("RESERVATION_API_URL", "http://localhost:9999")
    monkeypatch.setenv("RESERVATION_API_KEY", "test-key-per-gpu-limits")
    import app.main as main_module

    return main_module


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _node(name, *, classes=(GPU_CLASS_LABEL,), labels=None, annotations=None,
          gpus=4, unschedulable=False, ready="True"):
    return SimpleNamespace(
        metadata=SimpleNamespace(
            name=name, deletion_timestamp=None,
            labels=dict(labels or {}), annotations=annotations,
        ),
        spec=SimpleNamespace(
            taints=[
                SimpleNamespace(key=TOLERATION_KEY, value=c, effect="NoSchedule")
                for c in classes
            ],
            unschedulable=unschedulable,
        ),
        status=SimpleNamespace(
            allocatable={"nvidia.com/gpu": str(gpus)},
            conditions=[SimpleNamespace(type="Ready", status=ready)],
        ),
    )


def _container(requests=None, limits=None, restart_policy=None):
    return SimpleNamespace(
        resources=SimpleNamespace(requests=requests, limits=limits),
        restart_policy=restart_policy,
    )


def _gpu_container(gpus="1", cpu="4", memory="16Gi"):
    requests = {"nvidia.com/gpu": gpus}
    if cpu is not None:
        requests["cpu"] = cpu
    if memory is not None:
        requests["memory"] = memory
    return _container(requests)


def _pod(uid="uid-1", *, containers=None, phase="Pending", annotations=None,
         tolerations=None, conditions=None, gpu_class=GPU_CLASS_LABEL):
    return SimpleNamespace(
        metadata=SimpleNamespace(
            uid=uid, name=f"pod-{uid}", namespace=USERNAME,
            labels={"gpu-class": gpu_class}, annotations=annotations,
            creation_timestamp=datetime.now(timezone.utc), deletion_timestamp=None,
        ),
        status=SimpleNamespace(phase=phase, conditions=conditions),
        spec=SimpleNamespace(
            containers=containers if containers is not None else [_gpu_container()],
            init_containers=None,
            tolerations=tolerations or [],
            scheduling_gates=None,
        ),
    )


def _limited(state, gpu_class=GPU_CLASS_LABEL, **limits):
    """Give *gpu_class* the per-GPU limits ``cpu=`` / ``memory=`` (quantities)."""
    state.per_gpu_limits[gpu_class] = {
        resource: k8s_client._as_quantity(value) for resource, value in limits.items()
    }
    return state


def _state(*reservations) -> ControllerState:
    state = ControllerState()
    state.reservations = list(reservations)
    state.gpu_class_labels = {GPU_CLASS_ID: GPU_CLASS_LABEL}
    state.gpu_class_ids = {GPU_CLASS_LABEL: GPU_CLASS_ID}
    state.gpu_classes_known = True
    state.reservations_known = True
    return state


def _open_booking(res_id=1, gpu_count=2):
    now = datetime.now(timezone.utc)
    return reservation(
        res_id, start_utc=now - timedelta(minutes=30), end_utc=now + timedelta(hours=1),
        gpu_count=gpu_count, gpu_class_label=GPU_CLASS_LABEL,
    )


class _Recorder:
    """Stands in for ``emit_pending_pod_event`` as ``main`` calls it."""

    def __init__(self):
        self.calls: list[dict] = []

    async def __call__(self, uid, name, namespace, message, *, reason,
                       gpu_class=None, gpu_count=None):
        self.calls.append(dict(uid=uid, message=message, reason=reason,
                               gpu_class=gpu_class, gpu_count=gpu_count))

    @property
    def reasons(self):
        return [c["reason"] for c in self.calls]


def _lines(caplog, event):
    return [
        kv_fields(r.getMessage()) for r in caplog.records
        if f"event={event} " in r.getMessage() + " "
    ]


# ---------------------------------------------------------------------------
# k8s_client.get_node_per_gpu_limits
# ---------------------------------------------------------------------------


class TestNodeKeys:
    def test_a_label_or_an_annotation_declares_a_limit(self):
        by_label = _node("n", labels={MAX_CPU_PER_GPU: "8", MAX_MEMORY_PER_GPU: "64Gi"})
        by_annotation = _node("n", annotations={MAX_CPU_PER_GPU: "7500m"})
        assert get_node_per_gpu_limits(by_label) == {"cpu": D(8), "memory": D(64 * GI)}
        assert get_node_per_gpu_limits(by_annotation) == {"cpu": D("7.5")}

    @pytest.mark.parametrize("label,annotation", [("8", "6"), ("6", "8")])
    def test_both_on_one_node_hold_it_to_the_stricter(self, label, annotation):
        node = _node("n", labels={MAX_CPU_PER_GPU: label},
                     annotations={MAX_CPU_PER_GPU: annotation})
        assert get_node_per_gpu_limits(node) == {"cpu": D(6)}

    def test_a_node_declaring_nothing_bounds_nothing(self):
        assert get_node_per_gpu_limits(_node("n", labels={"other": "x"})) == {}

    @pytest.mark.parametrize("raw,reason", [
        ("eight", "not_a_quantity"), ("8 cores", "not_a_quantity"),
        ("0", "not_positive"), ("-4", "not_positive"),
    ])
    def test_an_unusable_value_is_ignored_and_named(self, caplog, raw, reason):
        node = _node("gpu-a1", annotations={MAX_CPU_PER_GPU: raw})
        with caplog.at_level(logging.WARNING, logger="app.k8s_client"):
            assert get_node_per_gpu_limits(node) == {}
        [line] = _lines(caplog, "k8s.node_limit_invalid")
        assert line["node"] == "gpu-a1"
        assert line["annotation"] == MAX_CPU_PER_GPU
        assert line["value"] == raw
        assert line["reason"] == reason

    @pytest.mark.parametrize("raw", ["NaN", "sNaN", "Infinity", "1e999999999", "1e-999999999"])
    def test_a_value_decimal_cannot_safely_handle_is_rejected_not_raised(
        self, caplog, raw
    ):
        # parse_quantity accepts every one of these.  A NaN would raise on the
        # first comparison -- failing the whole node snapshot, and every guard
        # reading it, over one label -- and the extremes render as
        # billion-digit strings.
        node = _node("n", labels={MAX_MEMORY_PER_GPU: raw})
        with caplog.at_level(logging.WARNING, logger="app.k8s_client"):
            assert get_node_per_gpu_limits(node) == {}
        [line] = _lines(caplog, "k8s.node_limit_invalid")
        assert line["reason"] == "not_a_quantity"

    def test_a_bad_annotation_does_not_spoil_a_good_label(self, caplog):
        node = _node("n", labels={MAX_MEMORY_PER_GPU: "32Gi"},
                     annotations={MAX_MEMORY_PER_GPU: "lots"})
        with caplog.at_level(logging.WARNING, logger="app.k8s_client"):
            assert get_node_per_gpu_limits(node) == {"memory": D(32 * GI)}
        assert len(_lines(caplog, "k8s.node_limit_invalid")) == 1

    def test_an_empty_value_is_silently_unset(self, caplog):
        node = _node("n", annotations={MAX_CPU_PER_GPU: "  "})
        with caplog.at_level(logging.WARNING, logger="app.k8s_client"):
            assert get_node_per_gpu_limits(node) == {}
        assert _lines(caplog, "k8s.node_limit_invalid") == []


# ---------------------------------------------------------------------------
# k8s_client.get_pod_cpu_memory_requests
# ---------------------------------------------------------------------------


def _requests_of(containers=(), init_containers=(), pod_resources=None, overhead=None):
    pod = SimpleNamespace(spec=SimpleNamespace(
        containers=list(containers), init_containers=list(init_containers),
        resources=pod_resources, overhead=overhead,
    ))
    return get_pod_cpu_memory_requests(pod)


class TestPodRequests:
    def test_containers_are_summed(self):
        got = _requests_of([_container({"cpu": "2", "memory": "8Gi"}),
                            _container({"cpu": "500m", "memory": "512Mi"})])
        assert got == {"cpu": D("2.5"), "memory": D(8 * GI + 512 * 2**20)}

    def test_a_limit_stands_in_for_an_unset_request(self):
        got = _requests_of([_container({"cpu": "2"}, {"cpu": "8", "memory": "32Gi"})])
        # The cpu request is set, so its limit does not count; memory has only a limit.
        assert got == {"cpu": D(2), "memory": D(32 * GI)}

    def test_the_largest_init_container_wins_over_a_smaller_sum(self):
        got = _requests_of(
            [_container({"cpu": "4"})],
            [_container({"cpu": "32"}), _container({"cpu": "1"})],
        )
        assert got == {"cpu": D(32)}

    def test_a_sidecar_runs_alongside_everything(self):
        got = _requests_of(
            [_container({"cpu": "4", "memory": "8Gi"})],
            [
                _container({"cpu": "1", "memory": "1Gi"}, restart_policy="Always"),
                _container({"cpu": "4"}),  # 4 + the sidecar's 1 while it runs
            ],
        )
        assert got == {"cpu": D(5), "memory": D(9 * GI)}

    def test_pod_level_resources_replace_the_container_total(self):
        got = _requests_of(
            [_container({"cpu": "4", "memory": "8Gi"})],
            pod_resources=SimpleNamespace(requests={"cpu": "16"}, limits=None),
        )
        assert got == {"cpu": D(16), "memory": D(8 * GI)}

    def test_runtime_class_overhead_is_not_the_pods_to_answer_for(self):
        got = _requests_of([_container({"cpu": "4"})], overhead={"cpu": "250m"})
        assert got == {"cpu": D(4)}

    def test_an_unusable_request_counts_as_nothing(self):
        got = _requests_of([_container({"cpu": "NaN", "memory": "Infinity"}),
                            _container({"cpu": "2"})])
        assert got == {"cpu": D(2)}

    def test_nothing_requested_is_absent(self):
        assert _requests_of([_container({"nvidia.com/gpu": "1"}),
                             SimpleNamespace(resources=None)]) == {}

    def test_a_minimal_stub_reads_too(self):
        # The shape most tests build: no init_containers, no pod-level fields.
        pod = SimpleNamespace(spec=SimpleNamespace(containers=[_gpu_container()]))
        assert get_pod_cpu_memory_requests(pod) == {"cpu": D(4), "memory": D(16 * GI)}


# ---------------------------------------------------------------------------
# k8s_client.snapshot_node_gpu_inventory(limits_out=)
# ---------------------------------------------------------------------------


class _FakeCoreV1:
    def __init__(self, nodes=(), pods=(), fail_nodes=False, fail_pods=False):
        self._nodes, self._pods = list(nodes), list(pods)
        self._fail_nodes, self._fail_pods = fail_nodes, fail_pods
        self.node_lists = 0

    def list_node(self):
        self.node_lists += 1
        if self._fail_nodes:
            raise RuntimeError("node LIST failed")
        return SimpleNamespace(items=self._nodes)

    def list_pod_for_all_namespaces(self, label_selector=None):
        if self._fail_pods:
            raise RuntimeError("pod LIST failed")
        return SimpleNamespace(items=self._pods)


class TestInventoryLimits:
    def _snapshot(self, monkeypatch, nodes):
        monkeypatch.setattr(k8s_client, "_core_v1", _FakeCoreV1(nodes=nodes))
        limits: dict = {}
        inventory = asyncio.run(k8s_client.snapshot_node_gpu_inventory(
            TOLERATION_KEY, limits_out=limits,
        ))
        return inventory, limits

    def test_every_node_of_a_class_is_listed_even_out_of_service(self, monkeypatch):
        inventory, limits = self._snapshot(monkeypatch, [
            _node("up", labels={MAX_CPU_PER_GPU: "8"}),
            _node("cordoned", labels={MAX_CPU_PER_GPU: "4"}, unschedulable=True),
            _node("down", ready="Unknown"),
        ])
        assert inventory == {GPU_CLASS_LABEL: {"up": 4}}
        assert limits == {GPU_CLASS_LABEL: {
            "up": {"cpu": D(8)}, "cordoned": {"cpu": D(4)}, "down": {},
        }}

    def test_a_node_of_two_classes_bounds_both(self, monkeypatch):
        _inventory, limits = self._snapshot(monkeypatch, [
            _node("n", classes=(GPU_CLASS_LABEL, OTHER_CLASS_LABEL),
                  annotations={MAX_MEMORY_PER_GPU: "64Gi"}),
        ])
        assert limits == {
            GPU_CLASS_LABEL: {"n": {"memory": D(64 * GI)}},
            OTHER_CLASS_LABEL: {"n": {"memory": D(64 * GI)}},
        }

    def test_one_bad_label_does_not_fail_the_snapshot(self, monkeypatch):
        inventory, limits = self._snapshot(monkeypatch, [
            _node("bad", labels={MAX_CPU_PER_GPU: "NaN"}),
            _node("good", labels={MAX_CPU_PER_GPU: "8"}),
        ])
        assert inventory == {GPU_CLASS_LABEL: {"bad": 4, "good": 4}}
        assert limits == {GPU_CLASS_LABEL: {"bad": {}, "good": {"cpu": D(8)}}}

    def test_a_node_outside_every_class_is_not_listed(self, monkeypatch):
        plain = _node("cpu-only", classes=(), labels={MAX_CPU_PER_GPU: "8"})
        _inventory, limits = self._snapshot(monkeypatch, [plain])
        assert limits == {}


# ---------------------------------------------------------------------------
# controller: the pure arithmetic
# ---------------------------------------------------------------------------


class TestArithmetic:
    def test_the_strictest_value_of_each_resource_wins(self):
        nodes = {
            "a": {"cpu": D(16), "memory": D(64 * GI)},
            "b": {"cpu": D(8)},
            "c": {},  # declares nothing: loosens nothing
        }
        assert strictest_per_gpu_limits(nodes) == {"cpu": D(8), "memory": D(64 * GI)}
        assert strictest_per_gpu_limits({}) == {}

    def test_agreement_is_by_value(self):
        assert per_gpu_limits_agree({"a": {"memory": D(64 * GI)},
                                     "b": {"memory": D(68719476736)}})
        assert per_gpu_limits_agree({"a": {}, "b": {}})
        assert per_gpu_limits_agree({})
        assert not per_gpu_limits_agree({"a": {"cpu": D(8)}, "b": {}})

    def test_the_allowance_scales_with_the_gpus_requested(self):
        limits = {"cpu": D(8), "memory": D(64 * GI)}
        within = {"cpu": D(16), "memory": D(128 * GI)}
        assert per_gpu_limit_excess(within, 2, limits) == ()
        assert per_gpu_limit_excess(within, 1, limits) == (
            LimitExcess("cpu", D(16), D(8), D(8)),
            LimitExcess("memory", D(128 * GI), D(64 * GI), D(64 * GI)),
        )

    def test_exactly_the_limit_is_allowed(self):
        assert per_gpu_limit_excess({"cpu": D("7.500")}, 1, {"cpu": D("7.5")}) == ()

    def test_only_what_is_over_is_reported(self):
        excess = per_gpu_limit_excess(
            {"cpu": D(4), "memory": D(100 * GI)}, 1, {"cpu": D(8), "memory": D(64 * GI)}
        )
        assert [e.resource for e in excess] == ["memory"]

    @pytest.mark.parametrize("gpus,limits", [(1, None), (1, {}), (0, {"cpu": D(1)})])
    def test_nothing_to_hold_a_pod_to_refuses_nothing(self, gpus, limits):
        assert per_gpu_limit_excess({"cpu": D(64)}, gpus, limits) == ()

    def test_a_resource_not_requested_counts_as_zero(self):
        assert per_gpu_limit_excess({}, 1, {"cpu": D(1), "memory": D(GI)}) == ()

    @pytest.mark.parametrize("resource,qty,text", [
        ("memory", D(64 * GI), "64Gi"),
        ("memory", D(128 * GI), "128Gi"),
        ("memory", D(1536 * GI), "1536Gi"),
        ("memory", D(64 * 10**9), "64G"),
        ("memory", D(1000), "1k"),
        ("memory", D(1023), "1023"),
        ("cpu", D("7.500"), "7.5"),
        ("cpu", D("1E+1"), "10"),
        ("cpu", D("0.25"), "0.25"),
        ("cpu", D(1000), "1000"),
        ("ephemeral-storage", D(2048 * GI), "2Ti"),
        ("example.com/nic", D(2), "2"),
    ])
    def test_quantities_read_back_as_written(self, resource, qty, text):
        assert format_quantity(resource, qty) == text


class TestInstall:
    def test_only_a_class_whose_declarations_changed_is_reported(self):
        state = ControllerState()
        first = state.install_per_gpu_limits({
            "a": {"n1": {"cpu": D(8)}},
            "b": {"n2": {}},
        })
        assert [c.gpu_class for c in first] == ["a", "b"]
        assert first[0].old == {} and first[0].new == {"cpu": D(8)}
        assert state.per_gpu_limits == {"a": {"cpu": D(8)}}  # b bounds nothing

        same = state.install_per_gpu_limits({
            "a": {"n1": {"cpu": D("8.0")}},  # the same value, written differently
            "b": {"n2": {}},
        })
        assert same == []

        gone = state.install_per_gpu_limits({"b": {"n2": {}}})
        assert [(c.gpu_class, c.old, c.new) for c in gone] == [("a", {"cpu": D(8)}, {})]
        assert state.per_gpu_limits == {}


# ---------------------------------------------------------------------------
# main._refresh_per_gpu_limits: what the operator is told
# ---------------------------------------------------------------------------


class TestOperatorLog:
    def _refresh(self, m, state, declared, caplog):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.main"):
            m._refresh_per_gpu_limits(state, declared)
        return {
            event: _lines(caplog, event)
            for event in ("node_limits.changed", "node_limits.inconsistent",
                          "node_limits.consistent")
        }

    def test_startup_states_what_each_class_enforces(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        logged = self._refresh(m, ControllerState(), {
            GPU_CLASS_LABEL: {
                "n1": {"cpu": D(8), "memory": D(64 * GI)},
                "n2": {"cpu": D(8), "memory": D(64 * GI)},
            },
            "unused": {"n3": {}},
        }, caplog)
        [changed] = logged["node_limits.changed"]
        assert changed["clabel"] == GPU_CLASS_LABEL
        assert changed["nodes"] == "2"
        assert changed["chg"] == "cpu_per_gpu,memory_per_gpu"
        assert changed["old.cpu_per_gpu"] == "null" and changed["new.cpu_per_gpu"] == "8"
        assert changed["new.memory_per_gpu"] == "64Gi"
        assert logged["node_limits.inconsistent"] == []
        assert logged["node_limits.consistent"] == []

    def test_disagreeing_nodes_are_warned_about_naming_who_declares_what(
        self, monkeypatch, caplog
    ):
        m = _main_module(monkeypatch)
        logged = self._refresh(m, ControllerState(), {GPU_CLASS_LABEL: {
            "gpu-a1": {"cpu": D(16)},
            "gpu-a2": {"cpu": D(16)},
            "gpu-b1": {"cpu": D(8)},
            "gpu-c1": {},
        }}, caplog)
        [warning] = logged["node_limits.inconsistent"]
        assert warning["clabel"] == GPU_CLASS_LABEL
        assert warning["nodes"] == "4"
        assert warning["cpu_per_gpu"] == "8"  # the strictest is what is enforced
        assert "memory_per_gpu" not in warning
        assert warning["detail"].startswith(
            "cpu_per_gpu 8 on gpu-b1; 16 on gpu-a1, gpu-a2; not set on gpu-c1."
        )

    def test_a_quiet_cluster_says_nothing(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = ControllerState()
        declared = {GPU_CLASS_LABEL: {"n1": {"cpu": D(8)}, "n2": {}}}
        m._refresh_per_gpu_limits(state, declared)
        logged = self._refresh(m, state, declared, caplog)
        assert all(lines == [] for lines in logged.values())

    def test_a_matching_new_node_says_nothing_and_a_differing_one_warns(
        self, monkeypatch, caplog
    ):
        m = _main_module(monkeypatch)
        state = ControllerState()
        m._refresh_per_gpu_limits(state, {GPU_CLASS_LABEL: {"n1": {"cpu": D(8)}}})
        logged = self._refresh(m, state, {GPU_CLASS_LABEL: {
            "n1": {"cpu": D(8)}, "n2": {"cpu": D(8)},
        }}, caplog)
        assert all(lines == [] for lines in logged.values())

        # A looser node joins: the class still enforces 8, but is now mixed.
        logged = self._refresh(m, state, {GPU_CLASS_LABEL: {
            "n1": {"cpu": D(8)}, "n2": {"cpu": D(8)}, "n3": {"cpu": D(12)},
        }}, caplog)
        assert logged["node_limits.changed"] == []
        [warning] = logged["node_limits.inconsistent"]
        assert "12 on n3" in warning["detail"]

    def test_a_stricter_new_node_moves_the_limit_and_warns(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = ControllerState()
        m._refresh_per_gpu_limits(state, {GPU_CLASS_LABEL: {"n1": {"cpu": D(8)}}})
        logged = self._refresh(m, state, {GPU_CLASS_LABEL: {
            "n1": {"cpu": D(8)}, "n2": {"cpu": D(4)},
        }}, caplog)
        [changed] = logged["node_limits.changed"]
        assert (changed["old.cpu_per_gpu"], changed["new.cpu_per_gpu"]) == ("8", "4")
        assert len(logged["node_limits.inconsistent"]) == 1
        assert state.per_gpu_limits == {GPU_CLASS_LABEL: {"cpu": D(4)}}

    def test_fixing_the_nodes_is_confirmed(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = ControllerState()
        m._refresh_per_gpu_limits(state, {GPU_CLASS_LABEL: {
            "n1": {"cpu": D(8)}, "n2": {"cpu": D(16)},
        }})
        logged = self._refresh(m, state, {GPU_CLASS_LABEL: {
            "n1": {"cpu": D(8)}, "n2": {"cpu": D(8)},
        }}, caplog)
        assert logged["node_limits.changed"] == []  # still 8
        [consistent] = logged["node_limits.consistent"]
        assert consistent["cpu_per_gpu"] == "8"

    def test_a_class_that_uses_no_limits_never_speaks(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = ControllerState()
        logged = self._refresh(m, state, {GPU_CLASS_LABEL: {"n1": {}}}, caplog)
        assert all(lines == [] for lines in logged.values())
        logged = self._refresh(m, state, {GPU_CLASS_LABEL: {"n1": {}, "n2": {}}}, caplog)
        assert all(lines == [] for lines in logged.values())

    def test_a_long_node_list_is_bounded(self, monkeypatch):
        m = _main_module(monkeypatch)
        nodes = {f"n{i:02}": {"cpu": D(16)} for i in range(12)}
        nodes["strict"] = {"cpu": D(8)}
        text = m._per_gpu_limit_breakdown(nodes)
        assert text == (
            "cpu_per_gpu 8 on strict; 16 on n00, n01, n02, n03, n04 (+7 more)"
        )


# ---------------------------------------------------------------------------
# Refusal: routing (pod_watch_loop)
# ---------------------------------------------------------------------------


class _FakeWatcher:
    def __init__(self, events):
        self._events = events

    async def events(self):
        for ev in self._events:
            yield ev


def _watch(monkeypatch, m, state, events, *, config=None):
    """Feed *events* through pod_watch_loop; admission and patching stubbed."""
    rec = _Recorder()
    batches: list[int] = []
    attempts: list[str] = []

    async def fake_admission(*args, **kwargs):
        batches.append(1)

    async def fake_apply(state_, uid, entry, gate=None, **kwargs):
        attempts.append(uid)
        return False

    monkeypatch.setattr(m, "PodWatcher", lambda **kw: _FakeWatcher(events))
    monkeypatch.setattr(m, "_run_ondemand_admission", fake_admission)
    monkeypatch.setattr(m, "_try_apply_toleration", fake_apply)
    monkeypatch.setattr(m, "emit_pending_pod_event", rec)
    asyncio.run(m.pod_watch_loop(state, None, config or make_config()))
    return rec, batches, attempts


def _jit_annotations():
    return {MIN_RUNTIME: "3600", USAGE_GROUP: GROUP_NAME}


class TestRefusedAtRouting:
    def test_a_pod_over_the_limit_takes_no_path_and_is_told(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = _limited(_state(_open_booking()), cpu="8", memory="64Gi")
        pod = _pod(containers=[_gpu_container(cpu="12", memory="16Gi")],
                   annotations=_jit_annotations())
        with caplog.at_level(logging.INFO, logger="app.main"):
            rec, batches, attempts = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert state.task_queue == {} and state.ondemand_candidates == {}
        assert batches == [] and attempts == []
        [call] = rec.calls
        assert call["reason"] == EXCEEDS_PER_GPU_LIMIT_REASON
        assert call["gpu_class"] == GPU_CLASS_LABEL and call["gpu_count"] == 1
        assert call["message"].startswith(
            f"This pod requests 12 CPUs with 1 GPU, but gpu-class {GPU_CLASS_LABEL} "
            f"nodes allow at most 8 CPUs per GPU. "
        )
        assert "Lower the pod's cpu request" in call["message"]
        [line] = _lines(caplog, "pod.refused")
        assert line["reason"] == "exceeds_per_gpu_limit"
        assert (line["cpu"], line["cpu_per_gpu"]) == ("12", "8")
        assert "memory" not in line  # within its limit, so not on the line

    def test_two_gpus_are_allowed_twice_as_much(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(_open_booking()), cpu="8", memory="64Gi")
        pod = _pod(containers=[_gpu_container(gpus="2", cpu="16", memory="128Gi")])
        rec, _batches, attempts = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert rec.calls == []
        assert attempts == ["uid-1"]  # routed to the open booking, fast path

    def test_over_both_names_both_and_the_total(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(), cpu="8", memory="64Gi")
        pod = _pod(containers=[_gpu_container(gpus="2", cpu="32", memory="256Gi")])
        rec, _b, _a = _watch(monkeypatch, m, state, [("ADDED", pod)])
        message = rec.calls[0]["message"]
        assert message.startswith(
            "This pod requests 32 CPUs and 256Gi of memory with 2 GPUs, but gpu-class "
            f"{GPU_CLASS_LABEL} nodes allow at most 8 CPUs and 64Gi of memory per GPU "
            "-- 16 CPUs and 128Gi of memory for 2 GPUs."
        )
        assert "Lower the pod's cpu and memory requests" in message

    def test_a_pod_within_the_limit_goes_on_demand_as_before(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(), cpu="8")
        pod = _pod(containers=[_gpu_container(cpu="8")], annotations=_jit_annotations())
        rec, batches, _a = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert rec.calls == []
        assert "uid-1" in state.ondemand_candidates and batches == [1]

    def test_another_classs_limit_does_not_apply(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(), gpu_class=OTHER_CLASS_LABEL, cpu="1")
        pod = _pod(containers=[_gpu_container(cpu="12")], annotations=_jit_annotations())
        rec, _b, _a = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert rec.calls == [] and "uid-1" in state.ondemand_candidates

    def test_before_any_node_data_nothing_is_refused(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _state()
        pod = _pod(containers=[_gpu_container(cpu="512")], annotations=_jit_annotations())
        rec, _b, _a = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert rec.calls == [] and "uid-1" in state.ondemand_candidates

    def test_a_resync_inside_the_repeat_is_not_restated(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = _limited(_state(), cpu="8")
        pod = _pod(containers=[_gpu_container(cpu="12")])
        with caplog.at_level(logging.INFO, logger="app.main"):
            rec, _b, _a = _watch(monkeypatch, m, state, [("ADDED", pod), ("ADDED", pod)])
        assert rec.reasons == [EXCEEDS_PER_GPU_LIMIT_REASON]
        assert len(_lines(caplog, "pod.refused")) == 2  # the operator sees each resync

    def test_a_modified_for_a_pod_on_no_path_is_silent(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = _limited(_state(), cpu="8")
        pod = _pod(containers=[_gpu_container(cpu="12")])
        with caplog.at_level(logging.INFO, logger="app.main"):
            rec, _b, _a = _watch(monkeypatch, m, state, [("MODIFIED", pod)])
        assert rec.calls == [] and _lines(caplog, "pod.refused") == []

    def test_a_modified_that_takes_a_queued_pod_off_its_path_tells_it(self, monkeypatch):
        # Queued for a booking before its class's nodes tightened.
        m = _main_module(monkeypatch)
        booking = _open_booking()
        state = _state(booking)
        pod = _pod(containers=[_gpu_container(cpu="12")])
        state.enqueue_pod("uid-1", pod.metadata.name, USERNAME, GPU_CLASS_LABEL, 1,
                          None, reservation=booking)
        _limited(state, cpu="8")
        rec, _b, attempts = _watch(monkeypatch, m, state, [("MODIFIED", pod)])
        assert state.task_queue == {} and attempts == []
        assert rec.reasons == [EXCEEDS_PER_GPU_LIMIT_REASON]

    def test_a_pod_not_pending_is_logged_but_not_told(self, monkeypatch, caplog):
        m = _main_module(monkeypatch)
        state = _limited(_state(), cpu="8")
        pod = _pod(containers=[_gpu_container(cpu="12")], phase="Running")
        with caplog.at_level(logging.INFO, logger="app.main"):
            rec, _b, _a = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert rec.calls == []
        assert len(_lines(caplog, "pod.refused")) == 1

    def test_the_switch_silences_the_event_but_not_the_refusal(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(_open_booking()), cpu="8")
        pod = _pod(containers=[_gpu_container(cpu="12")])
        rec, _b, attempts = _watch(
            monkeypatch, m, state, [("ADDED", pod)],
            config=make_config(pod_problem_event_enabled=False),
        )
        assert rec.calls == [] and attempts == [] and state.task_queue == {}

    def test_an_admitted_pod_is_never_rejudged(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(_open_booking()), cpu="1")
        tol = SimpleNamespace(key=TOLERATION_KEY, value=GPU_CLASS_LABEL,
                              effect="NoSchedule", operator="Equal")
        pod = _pod(containers=[_gpu_container(cpu="12")], phase="Running",
                   tolerations=[tol])
        pod.metadata.annotations = {"galends/booking-reference": "res-1"}
        rec, _b, _a = _watch(monkeypatch, m, state, [("ADDED", pod)])
        assert rec.calls == []
        assert state.occupancy == {1: {"uid-1": 1}}


# ---------------------------------------------------------------------------
# Refusal: JIT preflight, _try_apply_toleration, and the grant's cancel
# ---------------------------------------------------------------------------


def _candidate(uid="uid-1", gpus=1):
    now = datetime.now(timezone.utc)
    return OnDemandCandidate(
        pod_uid=uid, pod_name=f"pod-{uid}", pod_namespace=USERNAME,
        gpu_class_label=GPU_CLASS_LABEL, gpu_requested=gpus,
        min_runtime_seconds=600, pod_created_at=now, next_attempt_at=now,
        usage_group=GROUP_NAME,
    )


_GPU_GATED = [SimpleNamespace(
    type="PodScheduled", status="False", reason="Unschedulable",
    message="0/10 nodes are available: 5 Insufficient nvidia.com/gpu.",
)]


class TestRefusedInPreflight:
    def _preflight(self, monkeypatch, state, pod):
        m = _main_module(monkeypatch)
        rec = _Recorder()

        async def fake_read_pod(name, namespace):
            return pod

        monkeypatch.setattr(m, "read_pod", fake_read_pod)
        monkeypatch.setattr(m, "emit_pending_pod_event", rec)
        status, ask = asyncio.run(m._preflight_ondemand_candidate(
            state, make_config(), "uid-1", _candidate(),
        ))
        return m, status, ask, rec

    def test_limits_tightened_since_routing_drop_the_candidate(self, monkeypatch):
        state = _limited(_state(), memory="32Gi")
        pod = _pod(containers=[_gpu_container(memory="48Gi")], conditions=_GPU_GATED)
        m, status, ask, rec = self._preflight(monkeypatch, state, pod)
        assert (status, ask) == (m._PREFLIGHT_REMOVE, None)
        assert rec.reasons == [EXCEEDS_PER_GPU_LIMIT_REASON]

    def test_a_pod_within_them_is_offered(self, monkeypatch):
        state = _limited(_state(), memory="32Gi")
        pod = _pod(containers=[_gpu_container(memory="32Gi")], conditions=_GPU_GATED)
        m, status, ask, rec = self._preflight(monkeypatch, state, pod)
        assert status == m._PREFLIGHT_READY and ask is not None
        assert rec.calls == []


def _entry(res, uid="uid-1", gpus=1):
    return QueueEntry(
        pod_uid=uid, pod_name=f"pod-{uid}", pod_namespace=USERNAME,
        gpu_class_label=GPU_CLASS_LABEL, gpu_requested=gpus, reservation=res,
        next_attempt_at=datetime.now(timezone.utc),
    )


def _wire_admission(monkeypatch, m, pod):
    applied: list = []
    rec = _Recorder()

    async def fake_read_pod(name, namespace):
        return pod

    async def fake_apply(*args, **kwargs):
        applied.append(args)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "read_pod", fake_read_pod)
    monkeypatch.setattr(m, "apply_toleration", fake_apply)
    monkeypatch.setattr(m, "annotate_runtime_guarantee", noop)
    monkeypatch.setattr(m, "emit_runtime_guaranteed_event", noop)
    monkeypatch.setattr(m, "emit_pending_pod_event", rec)
    return applied, rec


class TestRefusedAtAdmission:
    def test_the_last_check_releases_the_budget_and_patches_nothing(self, monkeypatch):
        m = _main_module(monkeypatch)
        booking = _open_booking(gpu_count=2)
        state = _limited(_state(booking), cpu="8")
        applied, rec = _wire_admission(
            monkeypatch, m, _pod(containers=[_gpu_container(cpu="9")]),
        )
        result = asyncio.run(m._try_apply_toleration(
            state, "uid-1", _entry(booking), config=make_config(),
        ))
        assert result is True  # off the queue: retrying would only refuse again
        assert applied == []
        assert state.available(booking) == 2
        assert rec.reasons == [EXCEEDS_PER_GPU_LIMIT_REASON]

    def test_without_a_config_it_still_refuses(self, monkeypatch):
        m = _main_module(monkeypatch)
        booking = _open_booking()
        state = _limited(_state(booking), cpu="8")
        applied, rec = _wire_admission(
            monkeypatch, m, _pod(containers=[_gpu_container(cpu="9")]),
        )
        assert asyncio.run(m._try_apply_toleration(state, "uid-1", _entry(booking)))
        assert applied == [] and rec.calls == []

    def test_a_pod_within_the_limit_is_admitted(self, monkeypatch):
        m = _main_module(monkeypatch)
        booking = _open_booking()
        state = _limited(_state(booking), cpu="8")
        applied, rec = _wire_admission(
            monkeypatch, m, _pod(containers=[_gpu_container(cpu="8")]),
        )
        assert asyncio.run(m._try_apply_toleration(
            state, "uid-1", _entry(booking), config=make_config(),
        ))
        assert len(applied) == 1 and rec.calls == []
        assert state.available(booking) == 1

    def test_a_lease_granted_to_a_refused_pod_is_cancelled(self, monkeypatch):
        m = _main_module(monkeypatch)
        now = datetime.now(timezone.utc)
        lease = reservation(500, kind="on_demand", start_utc=now,
                            end_utc=now + timedelta(hours=1), gpu_count=1)
        state = _limited(_state(), cpu="8")
        applied, rec = _wire_admission(
            monkeypatch, m, _pod(containers=[_gpu_container(cpu="9")]),
        )

        class Client:
            def __init__(self):
                self.cancels: list = []

            async def create_ondemand_reservation(self, req):
                return LeaseAttempt(reservation=lease, status=201)

            async def cancel_reservation(self, rid, reason):
                self.cancels.append((rid, reason))
                return True

        client = Client()
        candidate = _candidate()
        ask = OnDemandAdmissionCandidate(
            pod_uid="uid-1", pod_created_at=now, username=USERNAME,
            group_name=GROUP_NAME, gpu_class_id=GPU_CLASS_ID, gpu_count=1,
            duration_seconds=1200,
        )
        done = asyncio.run(m._grant_and_admit(
            state, client, make_config(), "uid-1", candidate, ask,
        ))
        assert done is True
        assert applied == []
        assert client.cancels == [(500, "controller-revoked")]
        assert all(r.id != 500 for r in state.reservations)
        assert rec.reasons == [EXCEEDS_PER_GPU_LIMIT_REASON]


# ---------------------------------------------------------------------------
# The queue tick and the startup seed
# ---------------------------------------------------------------------------


def _tick(monkeypatch, m, state, core, **config):
    monkeypatch.setattr(k8s_client, "_core_v1", core)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "_apply_guarantee_status", noop)
    monkeypatch.setattr(m, "_apply_reservation_facts", noop)
    monkeypatch.setattr(m, "_run_ondemand_admission", noop)
    asyncio.run(m._run_queue_tick(state, None, make_config(
        pod_adoption_enabled=False, ondemand_merge_enabled=False, **config,
    )))


class TestTickAndSeed:
    NODES = [_node("n1", labels={MAX_CPU_PER_GPU: "8"}),
             _node("n2", labels={MAX_CPU_PER_GPU: "8"})]

    def test_the_tick_refreshes_the_limits_with_on_demand_off(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _state()
        core = _FakeCoreV1(nodes=self.NODES)
        _tick(monkeypatch, m, state, core, ondemand_lease_enabled=False)
        assert core.node_lists == 1
        assert state.per_gpu_limits == {GPU_CLASS_LABEL: {"cpu": D(8)}}

    def test_a_failed_node_list_leaves_the_limits_in_force(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = _limited(_state(), cpu="8")
        state.node_per_gpu_limits = {GPU_CLASS_LABEL: {"n1": {"cpu": D(8)}}}
        _tick(monkeypatch, m, state, _FakeCoreV1(fail_nodes=True))
        assert state.per_gpu_limits == {GPU_CLASS_LABEL: {"cpu": D(8)}}

    def test_a_queued_pod_is_held_to_the_limits_read_this_tick(self, monkeypatch):
        m = _main_module(monkeypatch)
        booking = _open_booking()
        state = _state(booking)
        state.task_queue["uid-1"] = _entry(booking)
        applied, rec = _wire_admission(
            monkeypatch, m, _pod(containers=[_gpu_container(cpu="12")]),
        )
        _tick(monkeypatch, m, state, _FakeCoreV1(nodes=self.NODES),
              ondemand_lease_enabled=False)
        assert applied == [] and state.task_queue == {}
        assert rec.reasons == [EXCEEDS_PER_GPU_LIMIT_REASON]

    def test_the_seed_installs_the_limits_with_on_demand_off(self, monkeypatch):
        m = _main_module(monkeypatch)
        state = ControllerState()
        monkeypatch.setattr(k8s_client, "_core_v1", _FakeCoreV1(nodes=self.NODES))
        asyncio.run(m._seed_node_feasibility(
            state, make_config(ondemand_lease_enabled=False),
        ))
        assert state.per_gpu_limits == {GPU_CLASS_LABEL: {"cpu": D(8)}}
        # The guard maps stay as they were: nothing reads them with on-demand off.
        assert state.node_free_by_class == {}

    def test_the_seed_installs_the_limits_before_a_failing_pod_list(
        self, monkeypatch, caplog
    ):
        m = _main_module(monkeypatch)
        state = ControllerState()
        monkeypatch.setattr(
            k8s_client, "_core_v1", _FakeCoreV1(nodes=self.NODES, fail_pods=True),
        )
        with caplog.at_level(logging.WARNING, logger="app.main"):
            asyncio.run(m._seed_node_feasibility(state, make_config()))
        assert state.per_gpu_limits == {GPU_CLASS_LABEL: {"cpu": D(8)}}
        assert len(_lines(caplog, "startup.node_feasibility_failed")) == 1


# ---------------------------------------------------------------------------
# Kubernetes Jobs: judged once, as a whole, before they are admitted
# ---------------------------------------------------------------------------

from tests import test_job_admission as jobs  # noqa: E402  (the Job builders)


def _job_obj(cpu="16", memory=None, *, mode="reservation", gpus=2, parallelism=2,
             annotations=None):
    """A managed Job whose pod template sets cpu / memory *limits* only: a pod
    template is not limits-to-requests defaulted, so the limits are what a
    reader must fall back to."""
    obj = jobs._job_obj(
        mode=mode, gpus=gpus, parallelism=parallelism,
        annotations={"galends/minimum-runtime-seconds": "3600", **(annotations or {})},
    )
    limits = {"nvidia.com/gpu": str(gpus)}
    if cpu is not None:
        limits["cpu"] = cpu
    if memory is not None:
        limits["memory"] = memory
    obj.spec.template.spec.containers = [
        SimpleNamespace(resources=SimpleNamespace(requests=None, limits=limits))
    ]
    return obj


class TestJobs:
    def test_the_view_reads_the_templates_requests_limits_standing_in(self, monkeypatch):
        m = _main_module(monkeypatch)
        view = m._job_view(_job_obj(cpu="16", memory="64Gi"), jobs._config())
        assert view.pod_requests == {"cpu": D(16), "memory": D(64 * GI)}

    def test_a_job_over_the_limit_is_not_admitted_and_is_told_why(self, monkeypatch):
        m = _main_module(monkeypatch)
        obj = _job_obj(cpu="16")
        api = jobs._JobApi(obj)
        rec = jobs._wire(monkeypatch, m, api)
        config = jobs._config()
        state = _limited(jobs._state(jobs._booking(1, gpus=4)), cpu="4")
        jobs._install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, jobs._Client(), config))

        assert api.patches == []
        assert not state.jobs["job-1"].admitted
        [(reason, kind, message)] = rec.events
        assert (reason, kind) == ("JobNotAdmissible", "Job")
        assert (
            f"each of its pods requests 16 CPUs with 2 GPUs, but gpu-class "
            f"{GPU_CLASS_LABEL} nodes allow at most 4 CPUs per GPU -- 8 CPUs for 2 GPUs"
        ) in message
        assert message.endswith("It stays suspended until that is fixed; if it looks "
                                "right, contact support.")

    def test_the_allowance_is_per_pod_not_per_job(self, monkeypatch):
        # Two 2-GPU pods at 8 CPUs each: within 4 per GPU, though the Job as a
        # whole requests 16 CPUs for its 4 GPUs.
        m = _main_module(monkeypatch)
        obj = _job_obj(cpu="8")
        api = jobs._JobApi(obj)
        rec = jobs._wire(monkeypatch, m, api)
        config = jobs._config()
        state = _limited(jobs._state(jobs._booking(1, gpus=4)), cpu="4")
        jobs._install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, jobs._Client(), config))

        assert len(api.patches) == 1 and state.jobs["job-1"].admitted
        assert [e[0] for e in rec.events] == ["JobAdmitted"]

    def test_an_on_demand_job_over_the_limit_asks_for_no_lease(self, monkeypatch):
        m = _main_module(monkeypatch)
        obj = _job_obj(cpu="16", mode="on-demand",
                       annotations={"galends/usage-group": GROUP_NAME})
        api = jobs._JobApi(obj)
        rec = jobs._wire(monkeypatch, m, api)
        config = jobs._config()
        state = _limited(jobs._state(), cpu="4")
        jobs._install(state, m, obj, config)
        client = jobs._Client({"job-1": jobs._lease(40, gpus=4)})

        asyncio.run(m._run_job_admission(state, client, config))

        assert client.creates == [] and api.patches == []
        assert "job-1" not in state.ondemand_candidates
        assert [e[0] for e in rec.events] == ["JobNotAdmissible"]

    def test_a_candidate_added_before_the_limit_tightened_is_dropped(self, monkeypatch):
        m = _main_module(monkeypatch)
        obj = _job_obj(cpu="16", mode="on-demand",
                       annotations={"galends/usage-group": GROUP_NAME})
        jobs._wire(monkeypatch, m, jobs._JobApi(obj))
        config = jobs._config()
        state = jobs._state()
        job = jobs._install(state, m, obj, config)
        m._ensure_job_candidate(state, config, job, datetime.now(timezone.utc))
        candidate = state.ondemand_candidates["job-1"]
        _limited(state, cpu="4")

        status, ask, _fit = asyncio.run(m._preflight_job_candidate(
            state, config, "job-1", candidate,
        ))
        assert (status, ask) == (m._PREFLIGHT_REMOVE, None)

    def test_the_unsuspend_itself_refuses_and_a_granted_lease_is_cancelled(
        self, monkeypatch
    ):
        # The limits tightened between the batch's preflight and the grant.
        m = _main_module(monkeypatch)
        obj = _job_obj(cpu="16", mode="on-demand",
                       annotations={"galends/usage-group": GROUP_NAME})
        api = jobs._JobApi(obj)
        jobs._wire(monkeypatch, m, api)
        config = jobs._config()
        state = jobs._state()
        job = jobs._install(state, m, obj, config)
        m._ensure_job_candidate(state, config, job, datetime.now(timezone.utc))
        candidate = state.ondemand_candidates["job-1"]
        _limited(state, cpu="4")
        client = jobs._Client()
        lease = jobs._lease(40, gpus=4)

        done = asyncio.run(m._admit_job_under_lease(
            state, client, config, candidate, lease, datetime.now(timezone.utc),
        ))

        assert done is False
        assert api.patches == []
        assert client.cancels == [(40, "controller-revoked")]
        assert all(r.id != 40 for r in state.reservations)

    def test_an_admitted_jobs_pod_is_not_judged_again_one_by_one(self, monkeypatch):
        # Admitted under the old limits; the class has since tightened.  Its
        # replacement pod is the same template as the ones already running, and
        # refusing it would only leave the gang short.
        m = _main_module(monkeypatch)
        pod = jobs._pod("p1")
        pod.spec.containers = [_gpu_container(gpus="2", cpu="16")]
        rec = jobs._wire(monkeypatch, m, pods={"p1": pod})
        config = jobs._config()
        state = _limited(jobs._state(jobs._booking(1, gpus=4)), cpu="4")
        state.jobs["job-1"] = jobs._managed(admitted=1, suspended=False)
        monkeypatch.setattr(m, "PodWatcher", lambda **kw: _FakeWatcher([("ADDED", pod)]))

        asyncio.run(m.pod_watch_loop(state, jobs._Client(), config))

        assert rec.tolerated == [("train-p1", "res-1")]
        assert not any(e[0] == EXCEEDS_PER_GPU_LIMIT_REASON for e in rec.events)

    def test_a_pending_jobs_pod_over_the_limit_is_held_not_refused(self, monkeypatch):
        m = _main_module(monkeypatch)
        pod = jobs._pod("p1")
        pod.spec.containers = [_gpu_container(gpus="2", cpu="16")]
        rec = jobs._wire(monkeypatch, m)
        config = jobs._config()
        state = _limited(jobs._state(), cpu="4")
        state.jobs["job-1"] = jobs._managed()
        monkeypatch.setattr(m, "PodWatcher", lambda **kw: _FakeWatcher([("ADDED", pod)]))

        asyncio.run(m.pod_watch_loop(state, jobs._Client(), config))

        assert "p1" in state.held_job_pods
        assert rec.events == []  # its Job is what is told, by the admission pass
