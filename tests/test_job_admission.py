"""Kubernetes Jobs admitted as a whole (``galends/admission-mode``).

A Job opts in with the label and is born suspended.  The controller unsuspends
it once every pod it runs at once is covered by one reservation -- one of its
owner's bookings that holds the whole Job, the booking it names, or a single
on-demand lease in its name -- and then admits each of its pods the ordinary
way, pinned to that reservation.  These tests pin each piece:

- what is read off the Job (GPUs derived from the template, limits included),
- which booking a Job is admitted under, waits for, or is told it cannot use,
- the Job-level budget claim that keeps its whole ask whole,
- the single unsuspend patch and the pods it releases,
- holding a Job's pods rather than routing them one by one,
- re-suspending a Job started without admission, or whose pods did not all
  start in time,
- one on-demand lease per Job, its key per attempt, and its teardown,
- preempting and evicting a Job as a whole, and re-linking it as a whole.

No Kubernetes or HTTP I/O: the boundary calls ``main`` makes are replaced on
the module, as elsewhere in this suite.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import k8s_client
from app.controller import (
    ControllerState,
    GpuPod,
    ManagedJob,
    PodRuntimeView,
    gang_slots,
    gang_slots_lost_to_claims,
)
from app.reservation_client import AdmissionSelection, LeaseAttempt
from tests.conftest import (
    GPU_CLASS_ID,
    GPU_CLASS_LABEL,
    GROUP_NAME,
    USERNAME,
    make_config,
    reservation,
)

NOW = datetime.now(timezone.utc)


def _main(monkeypatch):
    monkeypatch.setenv("RESERVATION_API_URL", "http://localhost:9999")
    monkeypatch.setenv("RESERVATION_API_KEY", "test-key-jobs")
    import app.main as main_module

    return main_module


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _container(gpus: int, *, limits_only: bool = True):
    quantity = {"nvidia.com/gpu": str(gpus)}
    return SimpleNamespace(
        resources=SimpleNamespace(requests=None if limits_only else quantity, limits=quantity)
    )


def _job_obj(
    uid="job-1",
    name="train",
    *,
    mode="reservation",
    suspend=True,
    parallelism=2,
    completions=None,
    succeeded=0,
    gpus=2,
    limits_only=True,
    annotations=None,
    labels=None,
    template_labels=None,
    generation=1,
    conditions=None,
    start_time=None,
    node_selector=None,
    managed_by=None,
    namespace=USERNAME,
):
    """A Job as the Kubernetes client returns it, reduced to what is read."""
    return SimpleNamespace(
        metadata=SimpleNamespace(
            uid=uid, name=name, namespace=namespace,
            labels={k8s_client.JOB_ADMISSION_MODE_LABEL: mode, **(labels or {})},
            annotations=dict(annotations or {}),
            creation_timestamp=NOW - timedelta(minutes=5),
            generation=generation,
        ),
        spec=SimpleNamespace(
            suspend=suspend, parallelism=parallelism, completions=completions,
            managed_by=managed_by,
            template=SimpleNamespace(
                metadata=SimpleNamespace(
                    labels={"gpu-class": GPU_CLASS_LABEL, **(template_labels or {})},
                ),
                spec=SimpleNamespace(
                    containers=[_container(gpus, limits_only=limits_only)],
                    node_selector=node_selector, affinity=None,
                ),
            ),
        ),
        status=SimpleNamespace(
            succeeded=succeeded, conditions=conditions, start_time=start_time, active=0,
        ),
    )


def _booking(res_id, *, start=None, end=None, gpus=4, username=USERNAME, group=None,
             gpu_class_id=GPU_CLASS_ID):
    return reservation(
        res_id,
        start_utc=start or NOW - timedelta(hours=1),
        end_utc=end or NOW + timedelta(hours=3),
        gpu_count=gpus, username=username, group=group, gpu_class_id=gpu_class_id,
        gpu_class_label=GPU_CLASS_LABEL,
    )


def _lease(res_id, *, gpus=4, status="active", minutes=60, username=USERNAME):
    return reservation(
        res_id, start_utc=NOW, end_utc=NOW + timedelta(minutes=minutes),
        kind="on_demand", gpu_count=gpus, gpu_class_label=GPU_CLASS_LABEL,
        username=username, status=status, with_user=True,
    )


def _state(*reservations) -> ControllerState:
    state = ControllerState()
    state.reservations = list(reservations)
    state.gpu_class_labels = {GPU_CLASS_ID: GPU_CLASS_LABEL}
    state.gpu_class_ids = {GPU_CLASS_LABEL: GPU_CLASS_ID}
    return state


def _managed(uid="job-1", *, mode="reservation", pods=2, gpus=2, runtime=3600,
             admitted=None, suspended=True, reservation_id=None, group=None,
             name="train") -> ManagedJob:
    return ManagedJob(
        uid=uid, name=name, namespace=USERNAME, created_at=NOW - timedelta(minutes=5),
        mode=mode, generation=1, suspended=suspended, finished=False,
        gpu_class_label=GPU_CLASS_LABEL, gpus_per_pod=gpus, pod_target=pods,
        group_label=group, usage_group=GROUP_NAME, usage_group_source="annotation",
        min_runtime_seconds=runtime, requested_reservation_id=reservation_id,
        admitted_reservation_id=admitted,
    )


def _pod(uid, *, job_uid="job-1", job_name="train", phase="Pending", tolerations=None,
         node_name=None, gpus=2, annotations=None, conditions=None):
    owner = None
    if job_uid is not None:
        owner = [SimpleNamespace(
            kind="Job", api_version="batch/v1", controller=True, uid=job_uid, name=job_name,
        )]
    return SimpleNamespace(
        metadata=SimpleNamespace(
            uid=uid, name=f"train-{uid}", namespace=USERNAME,
            labels={"gpu-class": GPU_CLASS_LABEL}, annotations=annotations,
            owner_references=owner, deletion_timestamp=None,
            creation_timestamp=NOW,
        ),
        status=SimpleNamespace(phase=phase, conditions=conditions),
        spec=SimpleNamespace(
            tolerations=tolerations or [], node_name=node_name,
            containers=[_container(gpus, limits_only=False)],
            scheduling_gates=None, node_selector=None, affinity=None,
        ),
    )


def _view(uid, *, reservation_id, gpus=2, node="n1", warning_at=None):
    return PodRuntimeView(
        uid=uid, namespace=USERNAME, name=f"train-{uid}", gpu_class=GPU_CLASS_LABEL,
        gpu_count=gpus, reservation_id=reservation_id, node_resident=True,
        terminating=False, node_name=node, termination_warning_at=warning_at,
    )


class _Conflict(Exception):
    """What the API server answers a write made against a stale version."""

    status = 409


class _JobApi:
    """The Job API calls main makes, against one in-memory Job.

    Writes are conditional on ``resource_version`` as the API server's are:
    *conflicts* stale writes are refused first (409), each bumping the
    version as if something else had written the Job meanwhile.
    """

    def __init__(self, job, *, fail=False, conflicts=0):
        self.job = job
        self.fail = fail
        self.conflicts = conflicts
        self.patches: list[tuple[bool, dict]] = []
        self.stamps: list[dict] = []
        self.versions: list = []
        job.metadata.resource_version = "1"

    def _check(self, resource_version):
        self.versions.append(resource_version)
        if self.conflicts:
            self.conflicts -= 1
            self.job.metadata.resource_version = str(int(self.job.metadata.resource_version) + 1)
            raise _Conflict()
        if resource_version not in (None, self.job.metadata.resource_version):
            raise _Conflict()

    def _apply(self, annotations):
        for key, value in annotations.items():
            if value is None:
                self.job.metadata.annotations.pop(key, None)
            else:
                self.job.metadata.annotations[key] = value
        self.job.metadata.resource_version = str(int(self.job.metadata.resource_version) + 1)

    async def patch(self, name, namespace, *, suspend, annotations, resource_version=None):
        if self.fail:
            raise RuntimeError("apiserver unavailable")
        self._check(resource_version)
        self.patches.append((suspend, dict(annotations)))
        if self.job.spec.suspend != suspend:
            self.job.metadata.generation += 1
        self.job.spec.suspend = suspend
        if not suspend and self.job.status.start_time is None:
            self.job.status.start_time = NOW
        self._apply(annotations)
        return self.job

    async def annotate(self, name, namespace, annotations, resource_version=None):
        self._check(resource_version)
        self.stamps.append(dict(annotations))
        self._apply(annotations)
        return self.job

    async def read(self, name, namespace):
        return self.job


def _wire(monkeypatch, m, api: _JobApi | None = None, *, pods=None):
    """Stub every Kubernetes call the Job paths make; record what they did."""
    record = SimpleNamespace(events=[], tolerated=[], deleted=[])

    if api is not None:
        monkeypatch.setattr(m, "patch_job_admission", api.patch)
        monkeypatch.setattr(m, "annotate_job", api.annotate)
        monkeypatch.setattr(m, "read_job", api.read)
    monkeypatch.setattr(m, "is_conflict", lambda exc: getattr(exc, "status", None) == 409)

    async def emit(uid, name, namespace, message, **kwargs):
        record.events.append((kwargs.get("reason"), kwargs.get("involved_kind", "Pod"), message))

    async def read_pod(name, namespace):
        for p in (pods or {}).values():
            if p.metadata.name == name:
                return p
        raise RuntimeError(f"no pod {name}")

    async def apply_toleration(name, namespace, pod, key, value, booking_reference):
        record.tolerated.append((name, booking_reference))

    async def delete_pod(name, namespace):
        record.deleted.append(name)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(m, "emit_pending_pod_event", emit)
    monkeypatch.setattr(m, "read_pod", read_pod)
    monkeypatch.setattr(m, "apply_toleration", apply_toleration)
    monkeypatch.setattr(m, "delete_pod", delete_pod)
    for name in (
        "annotate_runtime_guarantee", "emit_runtime_guaranteed_event",
        "emit_reservation_relinked_event", "emit_overstay_relinked_event",
        "emit_reservation_cancelled_event", "emit_preempted_event",
    ):
        monkeypatch.setattr(m, name, noop)
    return record


def _config(**overrides):
    return make_config(**{"job_admission_enabled": True, **overrides})


class _Client:
    def __init__(self, leases=None, *, cancel_result=True, selection=None):
        self.leases = leases or {}
        self.cancel_result = cancel_result
        self.selection = selection
        self.creates: list = []
        self.cancels: list[tuple[int, str]] = []

    async def create_ondemand_reservation(self, req):
        self.creates.append(req)
        lease = self.leases.get(req.idempotency_key)
        if lease is None:
            return LeaseAttempt(status=409, detail="no capacity", code="capacity_physical",
                                app_retryable=True)
        return LeaseAttempt(reservation=lease, status=201)

    async def cancel_reservation(self, reservation_id, reason):
        self.cancels.append((reservation_id, reason))
        return self.cancel_result

    async def select_ondemand_admissions(self, req):
        return self.selection


# ---------------------------------------------------------------------------
# What is read off the Job
# ---------------------------------------------------------------------------


class TestJobReaders:
    def test_template_gpus_fall_back_to_limits(self):
        # The usual way a GPU is asked for, and templates are not defaulted.
        assert k8s_client.get_template_gpu_count(_job_obj(gpus=4).spec.template) == 4

    def test_template_gpus_prefer_requests(self):
        job = _job_obj(gpus=2, limits_only=False)
        assert k8s_client.get_template_gpu_count(job.spec.template) == 2

    @pytest.mark.parametrize("parallelism,completions,succeeded,expected", [
        (None, None, 0, 1),     # both unset: one pod
        (4, None, 0, 4),        # work queue: parallelism
        (8, 4, 0, 4),           # never more than the completions owed
        (4, 4, 3, 1),           # three done: one left
        (4, 4, 4, 0),
    ])
    def test_pods_at_once(self, parallelism, completions, succeeded, expected):
        job = _job_obj(parallelism=parallelism, completions=completions, succeeded=succeeded)
        assert k8s_client.get_job_pod_target(job) == expected

    @pytest.mark.parametrize("raw,expected", [
        ("42", (42, None)), ("res-42", (42, None)), (" 42 ", (42, None)),
        ("abc", (None, "abc")), ("0", (None, "0")),
    ])
    def test_reservation_id(self, raw, expected):
        job = _job_obj(annotations={k8s_client.JOB_RESERVATION_ID_ANNOTATION: raw})
        assert k8s_client.get_job_reservation_id(job) == expected

    def test_owner_job_is_the_controller_reference(self):
        assert k8s_client.get_owner_job_ref(_pod("p1")) == ("job-1", "train")
        assert k8s_client.get_owner_job_uid(_pod("p1", job_uid=None)) is None

    def test_a_finished_job(self):
        done = [SimpleNamespace(type="Complete", status="True")]
        assert k8s_client.job_is_finished(_job_obj(conditions=done))
        assert not k8s_client.job_is_finished(_job_obj())

    def test_another_controllers_job(self):
        assert k8s_client.job_managed_elsewhere(_job_obj(managed_by="example.com/mpi")) == "managed_by"
        assert k8s_client.job_managed_elsewhere(
            _job_obj(labels={k8s_client.KUEUE_QUEUE_LABEL: "q"})
        ) == "kueue"
        assert k8s_client.job_managed_elsewhere(
            _job_obj(managed_by="kubernetes.io/job-controller")
        ) is None


class TestJobView:
    def test_the_ask_is_derived_from_the_spec(self, monkeypatch):
        m = _main(monkeypatch)
        job = m._job_view(_job_obj(parallelism=4, gpus=2, annotations={
            "galends/minimum-runtime-seconds": "7200",
        }), _config())
        assert (job.pod_target, job.gpus_per_pod, job.total_gpus) == (4, 2, 8)
        assert job.min_runtime_seconds == 7200
        assert job.problems == ()

    def test_a_booking_backed_job_must_say_how_long_it_runs(self, monkeypatch):
        m = _main(monkeypatch)
        job = m._job_view(_job_obj(mode="reservation"), _config())
        assert job.problems == ("no_duration",)

    def test_a_pinned_job_needs_the_reservation_it_names(self, monkeypatch):
        m = _main(monkeypatch)
        job = m._job_view(_job_obj(mode="reservation-id"), _config())
        assert job.problems == ("no_reservation_id",)

    def test_an_unknown_mode_and_no_gpus(self, monkeypatch):
        m = _main(monkeypatch)
        job = m._job_view(_job_obj(mode="later", gpus=0), _config())
        assert "unknown_mode" in job.problems and "no_gpu_request" in job.problems

    def test_an_on_demand_job_needs_a_usage_group(self, monkeypatch):
        m = _main(monkeypatch)
        job = m._job_view(_job_obj(mode="on-demand", annotations={
            "galends/minimum-runtime-seconds": "600",
        }), _config())
        assert job.problems == ("no_usage_group",)
        named = m._job_view(_job_obj(mode="on-demand", annotations={
            "galends/minimum-runtime-seconds": "600", "galends/usage-group": GROUP_NAME,
        }), _config())
        assert named.problems == () and named.usage_group == GROUP_NAME

    def test_the_record_it_carries_is_read_back(self, monkeypatch):
        m = _main(monkeypatch)
        job = m._job_view(_job_obj(suspend=False, annotations={
            "galends/minimum-runtime-seconds": "600",
            "galends/booking-reference": "res-7",
            "galends/admission-attempt": "2",
        }), _config())
        assert job.admitted and job.admitted_reservation_id == 7
        assert job.admission_attempt == 2


# ---------------------------------------------------------------------------
# Which booking a Job is admitted under
# ---------------------------------------------------------------------------


class TestPlanJobReservation:
    def test_an_open_booking_with_room_admits_it(self):
        state = _state(_booking(1, gpus=4))
        plan = state.plan_job_reservation(_managed(pods=2, gpus=2), NOW)
        assert (plan.action, plan.reason, plan.reservation.id) == ("admit", "open", 1)

    def test_a_booking_too_small_for_the_whole_job_is_not_enough(self):
        state = _state(_booking(1, gpus=2))
        plan = state.plan_job_reservation(_managed(pods=2, gpus=2), NOW)
        assert (plan.action, plan.reason) == ("blocked", "too_small")

    def test_a_booking_ending_before_the_job_would_is_not_enough(self):
        state = _state(_booking(1, gpus=4, end=NOW + timedelta(minutes=30)))
        plan = state.plan_job_reservation(_managed(runtime=3600), NOW)
        assert (plan.action, plan.reason) == ("blocked", "too_short")

    def test_a_back_to_back_booking_lengthens_the_runway(self):
        first = _booking(1, gpus=4, end=NOW + timedelta(minutes=30))
        second = _booking(2, gpus=4, start=NOW + timedelta(minutes=30), end=NOW + timedelta(hours=2))
        plan = _state(first, second).plan_job_reservation(_managed(runtime=3600), NOW)
        assert (plan.action, plan.reservation.id) == ("admit", 1)

    def test_a_future_booking_is_waited_for(self):
        state = _state(_booking(1, start=NOW + timedelta(hours=1), end=NOW + timedelta(hours=4)))
        plan = state.plan_job_reservation(_managed(), NOW)
        assert (plan.action, plan.reason, plan.reservation.id) == ("wait", "not_open", 1)

    def test_a_full_booking_is_waited_on(self):
        state = _state(_booking(1, gpus=4))
        state.record_placement(1, "notebook", 2)
        plan = state.plan_job_reservation(_managed(pods=2, gpus=2), NOW)
        assert (plan.action, plan.reason) == ("wait", "full")

    def test_another_users_booking_is_not_a_match(self):
        state = _state(_booking(1, username="bob"))
        assert state.plan_job_reservation(_managed(), NOW).reason == "no_reservation"

    def test_the_longest_guarantee_wins(self):
        short = _booking(1, gpus=4, end=NOW + timedelta(hours=2))
        long = _booking(2, gpus=4, end=NOW + timedelta(hours=5))
        plan = _state(short, long).plan_job_reservation(_managed(), NOW)
        assert plan.reservation.id == 2

    def test_a_named_booking_is_used_whatever_its_runway(self):
        state = _state(_booking(5, gpus=4, end=NOW + timedelta(minutes=10)))
        job = _managed(mode="reservation-id", reservation_id=5, runtime=None)
        assert state.plan_job_reservation(job, NOW).action == "admit"

    @pytest.mark.parametrize("booking,reason", [
        (None, "not_found"),
        (_booking(5, username="bob"), "not_yours"),
        (_booking(5, gpus=2), "too_small"),
        (_booking(5, start=NOW - timedelta(hours=3), end=NOW - timedelta(hours=1)), "ended"),
    ])
    def test_a_named_booking_that_cannot_be_used(self, booking, reason):
        state = _state(*([booking] if booking else []))
        job = _managed(mode="reservation-id", reservation_id=5, runtime=None)
        plan = state.plan_job_reservation(job, NOW)
        assert (plan.action, plan.reason) == ("blocked", reason)
        if reason == "not_yours":
            assert plan.reservation is None  # nothing about another user's booking

    def test_a_named_booking_not_open_yet_is_waited_for(self):
        state = _state(_booking(5, start=NOW + timedelta(hours=1), end=NOW + timedelta(hours=3)))
        job = _managed(mode="reservation-id", reservation_id=5, runtime=None)
        assert state.plan_job_reservation(job, NOW).reason == "not_open"


# ---------------------------------------------------------------------------
# A record the controller did not write
# ---------------------------------------------------------------------------


OTHER_USER = "mallory"
OTHER_CLASS_ID = GPU_CLASS_ID + 1


class TestForgedRecord:
    """The Job's record (``galends/booking-reference``) is an annotation its
    owner can write as freely as the controller can.  One naming a reservation
    the controller would never have admitted the Job under -- another user's,
    another class's -- is acted on for nothing: no pod is admitted under it,
    none of its GPUs are claimed or its nodes counted, it vouches for nothing
    against no-show, and no lease it names is cancelled.  Each case has its
    control: the same Job on its owner's own reservation does all of those."""

    def test_it_claims_nothing_on_another_users_booking(self):
        theirs = _booking(1, gpus=8, username=OTHER_USER)
        state = _state(theirs)
        job = _managed(pods=2, gpus=2, admitted=1, suspended=False)
        state.jobs["job-1"] = job

        assert state.job_record_check(job) == (None, "not_yours")
        assert state.job_claim(job) == 0
        assert state.available(theirs) == 8
        assert state.job_vouched_reservation_ids() == []

        state.reservations = [_booking(1, gpus=8)]
        assert state.job_record_reservation(job) is not None
        assert state.job_claim(job) == 4
        assert state.job_vouched_reservation_ids() == [1]

    def test_it_counts_no_node_claim(self):
        state = _state(_booking(1, gpus=8, username=OTHER_USER))
        state.node_free_by_node_class = {GPU_CLASS_LABEL: {"n1": 8}}
        state.jobs["job-1"] = _managed(pods=2, gpus=2, admitted=1, suspended=False)

        assert state.node_claim_sizes(GPU_CLASS_LABEL, None) == []

        state.reservations = [_booking(1, gpus=8)]
        assert state.node_claim_sizes(GPU_CLASS_LABEL, None) == [2, 2]

    def test_another_class_is_no_better(self):
        other = _booking(1, gpus=8, gpu_class_id=OTHER_CLASS_ID)
        state = _state(other)
        state.gpu_class_labels[OTHER_CLASS_ID] = "a100"
        job = _managed(pods=2, gpus=2, admitted=1, suspended=False)
        state.jobs["job-1"] = job

        assert state.job_record_check(job) == (None, "wrong_class")
        assert state.available(other) == 8

    def test_a_record_naming_nothing_known_is_not_evidence_of_anything(self):
        # A reservation not fetched yet, or gone: no mismatch to report.
        state = _state()
        job = _managed(pods=2, gpus=2, admitted=99, suspended=False)
        assert state.job_record_check(job) == (None, None)

    def test_its_pods_are_held_not_admitted(self, monkeypatch, caplog):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={
            "galends/minimum-runtime-seconds": "3600", "galends/booking-reference": "res-1",
        })
        pods = {"p1": _pod("p1")}
        rec = _wire(monkeypatch, m, _JobApi(obj), pods=pods)
        config = _config()
        state = _state(_booking(1, gpus=8, username=OTHER_USER))
        job = _install(state, m, obj, config)

        with caplog.at_level("WARNING"):
            asyncio.run(m._route_job_pod(
                state, config, pods["p1"], job, 2, GPU_CLASS_LABEL, None,
            ))

        assert "p1" in state.held_job_pods and "p1" not in state.task_queue
        assert rec.tolerated == [] and state.occupancy.get(1) is None
        assert "event=job.record_invalid" in caplog.text
        assert "reason=not_yours" in caplog.text

    def test_its_pods_are_admitted_under_its_owners_own_reservation(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={
            "galends/minimum-runtime-seconds": "3600", "galends/booking-reference": "res-1",
        })
        pods = {"p1": _pod("p1")}
        rec = _wire(monkeypatch, m, _JobApi(obj), pods=pods)
        config = _config()
        state = _state(_booking(1, gpus=8))
        job = _install(state, m, obj, config)

        asyncio.run(m._route_job_pod(state, config, pods["p1"], job, 2, GPU_CLASS_LABEL, None))

        assert rec.tolerated == [("train-p1", "res-1")]

    @pytest.mark.parametrize("owner,cancels", [
        (OTHER_USER, []), (USERNAME, [(61, "controller-revoked")]),
    ])
    def test_holding_it_cancels_only_its_owners_lease(self, monkeypatch, owner, cancels):
        m = _main(monkeypatch)
        obj = _job_obj(mode="on-demand", suspend=False, annotations={
            "galends/minimum-runtime-seconds": "3600", "galends/usage-group": GROUP_NAME,
            "galends/booking-reference": "res-61", "galends/admission-hold": "true",
        })
        api = _JobApi(obj)
        _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_lease(61, gpus=4, username=owner))
        _install(state, m, obj, config)
        client = _Client()

        asyncio.run(m._run_job_admission(state, client, config))

        assert api.patches[-1][0] is True  # suspended either way
        assert client.cancels == cancels

    @pytest.mark.parametrize("owner,cancels", [
        (OTHER_USER, []), (USERNAME, [(62, "pod-terminated")]),
    ])
    def test_finishing_cancels_only_its_owners_lease(self, monkeypatch, owner, cancels):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(62, gpus=4, username=owner))
        done = _job_obj(mode="on-demand", suspend=False, conditions=[
            SimpleNamespace(type="Complete", status="True"),
        ], annotations={"galends/booking-reference": "res-62"})
        client = _Client()

        asyncio.run(m._handle_job_event(state, client, config, "MODIFIED", done))

        assert client.cancels == cancels

    @pytest.mark.parametrize("owner,cancels", [
        (OTHER_USER, []), (USERNAME, [(63, "pod-terminated")]),
    ])
    def test_deleting_it_cancels_only_its_owners_lease(self, monkeypatch, owner, cancels):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(63, gpus=4, username=owner))
        obj = _job_obj(mode="on-demand", suspend=False, annotations={
            "galends/booking-reference": "res-63",
        })
        _install(state, m, obj, config)

        async def lookup_job(name, namespace, uid):
            return "gone", None

        monkeypatch.setattr(m, "lookup_job", lookup_job)
        client = _Client()

        asyncio.run(m._handle_job_event(state, client, config, "DELETED", obj))

        assert client.cancels == cancels


# ---------------------------------------------------------------------------
# The Job-level budget claim
# ---------------------------------------------------------------------------


class TestJobClaim:
    def test_an_admitted_job_holds_its_whole_ask_before_its_pods_exist(self):
        booking = _booking(1, gpus=8)
        state = _state(booking)
        state.jobs["job-1"] = _managed(pods=2, gpus=2, admitted=1, suspended=False)
        # Another pod of the owner's sees the Job's 4 GPUs as taken ...
        assert state.available(booking) == 4
        # ... the Job's own pods do not ...
        assert state.available(booking, job_uid="job-1") == 8
        # ... and a booking boundary still has to free them.
        assert state.available(booking, net_of_job_claims=False) == 8

    def test_the_claim_shrinks_as_its_pods_are_admitted(self):
        booking = _booking(1, gpus=8)
        state = _state(booking)
        state.jobs["job-1"] = _managed(pods=2, gpus=2, admitted=1, suspended=False)
        state.record_placement(1, "p1", 2)
        state.pod_jobs["p1"] = "job-1"
        assert state.job_claim(state.jobs["job-1"]) == 2
        assert state.available(booking) == 4  # 2 occupied + 2 still claimed

    def test_two_jobs_cannot_both_be_admitted_into_one_booking(self):
        booking = _booking(1, gpus=4)
        state = _state(booking)
        state.jobs["job-1"] = _managed("job-1", pods=2, gpus=2, admitted=1, suspended=False)
        second = _managed("job-2", pods=2, gpus=2)
        state.jobs["job-2"] = second
        assert state.plan_job_reservation(second, NOW).reason == "full"

    def test_a_pending_job_vouches_for_the_booking_it_waits_for(self):
        state = _state(_booking(1))
        job = _managed()
        job.target_reservation_id = 1
        state.jobs[job.uid] = job
        state.noshow_deadlines[1] = NOW - timedelta(minutes=1)
        state.refresh_claimed_reservations(state.job_vouched_reservation_ids(), NOW)
        state.check_noshow_deadlines(NOW)
        assert 1 not in state.noshow_reservation_ids


class TestUpsertJob:
    def test_an_older_spec_does_not_undo_the_controllers_patch(self):
        state = ControllerState()
        newer = _managed(admitted=1, suspended=False)
        newer.generation = 3
        state.upsert_job(newer)
        stale = _managed(suspended=True)
        stale.generation = 2
        state.upsert_job(stale)
        assert state.jobs["job-1"].admitted

    def test_in_memory_fields_carry_over(self):
        state = ControllerState()
        first = _managed()
        first.target_reservation_id = 9
        first.next_attempt_at = NOW
        state.upsert_job(first)
        state.upsert_job(_managed())
        assert state.jobs["job-1"].target_reservation_id == 9


class TestGangArithmetic:
    def test_slots_per_node_never_split_a_pod(self):
        assert gang_slots({"a": 3, "b": 4, "c": 1}, ["a", "b", "c"], 2) == 3

    def test_claims_cost_at_most_their_rounded_up_slots(self):
        assert gang_slots_lost_to_claims([1, 4], 2) == 3


# ---------------------------------------------------------------------------
# Admitting a booking-backed Job
# ---------------------------------------------------------------------------


def _install(state, m, obj, config):
    state.upsert_job(m._job_view(obj, config))
    return state.jobs[obj.metadata.uid]


class TestAdmission:
    def test_a_job_is_unsuspended_in_one_patch_with_its_record(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert len(api.patches) == 1
        suspend, annotations = api.patches[0]
        assert suspend is False
        assert annotations["galends/booking-reference"] == "res-1"
        assert annotations["galends/admission-attempt"] == "0"
        assert "galends/admitted-at" in annotations
        assert state.jobs["job-1"].admitted
        assert [e[0] for e in rec.events] == ["JobAdmitted"]
        assert rec.events[0][1] == "Job"

    def test_its_held_pods_are_admitted_under_its_reservation(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj)
        pods = {"p1": _pod("p1"), "p2": _pod("p2")}
        rec = _wire(monkeypatch, m, api, pods=pods)
        config = _config()
        state = _state(_booking(1, gpus=4))
        job = _install(state, m, obj, config)
        for uid in pods:
            asyncio.run(m._route_job_pod(state, config, pods[uid], job, 2, GPU_CLASS_LABEL, None))
        assert set(state.held_job_pods) == {"p1", "p2"}

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert sorted(rec.tolerated) == [("train-p1", "res-1"), ("train-p2", "res-1")]
        assert state.occupancy[1] == {"p1": 2, "p2": 2}
        assert state.pod_jobs == {"p1": "job-1", "p2": "job-1"}
        assert not state.held_job_pods

    def test_a_job_that_cannot_be_admitted_as_written_is_told_why(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj()  # reservation mode, no duration
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches == []
        assert rec.events and rec.events[0][0] == "JobNotAdmissible"
        assert "galends/minimum-runtime-seconds" in rec.events[0][2]

    def test_a_job_waiting_for_its_booking_is_told_so(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, start=NOW + timedelta(hours=1), end=NOW + timedelta(hours=4)))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches == []
        assert rec.events[0][0] == "WaitingForReservation"
        assert state.jobs["job-1"].target_reservation_id == 1

    def test_fragmented_gpus_hold_it(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        # Two 2-GPU pods, but only one GPU free on each of three nodes.
        state.install_node_inventory({GPU_CLASS_LABEL: {"a": 1, "b": 1, "c": 1}}, {})
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches == []
        assert rec.events[0][0] == "JobDoesNotFit"

    def test_a_job_started_without_admission_is_suspended_again(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={"galends/minimum-runtime-seconds": "60"})
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state()
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches and api.patches[0][0] is True
        assert rec.events[0][0] == "JobSuspended"
        assert state.jobs["job-1"].suspended


# ---------------------------------------------------------------------------
# A Job's pods are routed only to its reservation
# ---------------------------------------------------------------------------


class _FakeWatcher:
    def __init__(self, events):
        self._events = events

    async def events(self):
        for event in self._events:
            yield event


class TestPodRouting:
    def test_a_pending_jobs_pod_is_held_not_leased(self, monkeypatch):
        m = _main(monkeypatch)
        rec = _wire(monkeypatch, m)
        config = _config()
        state = _state()
        job = _managed(runtime=600)
        state.jobs[job.uid] = job
        pod = _pod("p1", annotations={"galends/minimum-runtime-seconds": "600",
                                      "galends/usage-group": GROUP_NAME})
        monkeypatch.setattr(m, "PodWatcher", lambda **kw: _FakeWatcher([("ADDED", pod)]))

        asyncio.run(m.pod_watch_loop(state, _Client(), config))

        assert "p1" in state.held_job_pods
        assert "p1" not in state.ondemand_candidates
        assert "p1" not in state.task_queue
        assert rec.tolerated == []

    def test_an_admitted_jobs_pod_is_admitted_under_its_reservation(self, monkeypatch):
        m = _main(monkeypatch)
        pod = _pod("p1")
        rec = _wire(monkeypatch, m, pods={"p1": pod})
        config = _config()
        # Another booking of the owner's opens sooner: the pod must not go there.
        state = _state(_booking(1, gpus=4), _booking(2, gpus=4, end=NOW + timedelta(hours=1)))
        state.jobs["job-1"] = _managed(admitted=1, suspended=False)
        monkeypatch.setattr(m, "PodWatcher", lambda **kw: _FakeWatcher([("ADDED", pod)]))

        asyncio.run(m.pod_watch_loop(state, _Client(), config))

        assert rec.tolerated == [("train-p1", "res-1")]
        assert state.pod_jobs["p1"] == "job-1"

    def test_its_pod_ending_never_cancels_the_jobs_lease(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        client = _Client()
        state = _state(_lease(9))
        state.jobs["job-1"] = _managed(mode="on-demand", admitted=9, suspended=False)
        pod = _pod("p1", annotations={"galends/booking-reference": "res-9"})

        cancelled = asyncio.run(m._teardown_ondemand_lease(state, client, pod))

        assert cancelled is False and client.cancels == []

    def test_an_ordinary_jobs_pod_is_read_once(self, monkeypatch):
        m = _main(monkeypatch)
        reads = []

        async def read_job(name, namespace):
            reads.append(name)
            obj = _job_obj(uid="job-9", name=name)
            obj.metadata.labels = {}
            return obj

        monkeypatch.setattr(m, "read_job", read_job)
        state = _state()
        config = _config()
        pod = _pod("p1", job_uid="job-9", job_name="plain")
        assert asyncio.run(m._owner_job(state, config, pod)) is None
        assert asyncio.run(m._owner_job(state, config, pod)) is None
        assert reads == ["plain"]


# ---------------------------------------------------------------------------
# The start timeout
# ---------------------------------------------------------------------------


class TestStartTimeout:
    def _admitted(self, m, monkeypatch, *, started=NOW - timedelta(minutes=20), mode="reservation"):
        obj = _job_obj(mode=mode, suspend=False, start_time=started, annotations={
            "galends/minimum-runtime-seconds": "3600",
            "galends/usage-group": GROUP_NAME,
            "galends/booking-reference": "res-9",
        })
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        return obj, api, rec

    def test_a_job_whose_pods_did_not_all_bind_is_suspended_and_requeued(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, rec = self._admitted(m, monkeypatch, mode="on-demand")
        config = _config(job_start_timeout_seconds=600)
        state = _state(_lease(9))
        _install(state, m, obj, config)
        # One of its two pods bound, the other not.
        state.gpu_pods = {
            "p1": GpuPod(USERNAME, "train-p1", GPU_CLASS_LABEL, 2, node_name="n1"),
            "p2": GpuPod(USERNAME, "train-p2", GPU_CLASS_LABEL, 2),
        }
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}
        client = _Client()

        asyncio.run(m._run_job_admission(state, client, config))

        suspend, annotations = api.patches[-1]
        assert suspend is True
        assert annotations["galends/booking-reference"] is None
        assert annotations["galends/admission-attempt"] == "1"
        assert client.cancels == [(9, "controller-revoked")]
        job = state.jobs["job-1"]
        assert job.pending and job.admission_attempt == 1
        assert job.next_attempt_at is not None and job.next_attempt_at > NOW
        assert rec.events[-1][0] == "JobSuspended"

    def test_a_job_whose_pods_all_bound_is_marked_started(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, _rec = self._admitted(m, monkeypatch)
        config = _config(job_start_timeout_seconds=600)
        state = _state(_booking(9))
        _install(state, m, obj, config)
        state.gpu_pods = {
            uid: GpuPod(USERNAME, f"train-{uid}", GPU_CLASS_LABEL, 2, node_name="n1")
            for uid in ("p1", "p2")
        }
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches == []
        assert "galends/started-at" in api.stamps[0]
        assert state.jobs["job-1"].started_at is not None

    def test_zero_disables_it(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, _rec = self._admitted(m, monkeypatch)
        config = _config(job_start_timeout_seconds=0)
        state = _state(_booking(9))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches == []


# ---------------------------------------------------------------------------
# One on-demand lease per Job
# ---------------------------------------------------------------------------


class TestOnDemandJob:
    def _pending(self, m, monkeypatch, *, attempt=0, fail=False):
        annotations = {
            "galends/minimum-runtime-seconds": "1800", "galends/usage-group": GROUP_NAME,
        }
        if attempt:
            annotations["galends/admission-attempt"] = str(attempt)
        obj = _job_obj(mode="on-demand", parallelism=3, gpus=2, annotations=annotations)
        api = _JobApi(obj, fail=fail)
        rec = _wire(monkeypatch, m, api)
        return obj, api, rec

    def test_one_lease_covers_every_pod_and_unsuspends_the_job(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, rec = self._pending(m, monkeypatch)
        config = _config()
        state = _state()
        _install(state, m, obj, config)
        client = _Client({"job-1": _lease(40, gpus=6)})

        asyncio.run(m._run_job_admission(state, client, config))

        assert len(client.creates) == 1
        req = client.creates[0]
        assert (req.gpu_count, req.idempotency_key) == (6, "job-1")
        assert req.duration_seconds == 1800 + 10 * 60
        assert "job" in req.notes
        assert api.patches[0][1]["galends/booking-reference"] == "res-40"
        assert state.jobs["job-1"].admitted
        assert "job-1" not in state.ondemand_candidates
        assert any(e[0] == "JobAdmitted" for e in rec.events)

    def test_a_later_attempt_asks_under_its_own_key(self, monkeypatch):
        m = _main(monkeypatch)
        obj, _api, _rec = self._pending(m, monkeypatch, attempt=2)
        config = _config()
        state = _state()
        _install(state, m, obj, config)
        client = _Client({"job-1.2": _lease(41, gpus=6)})

        asyncio.run(m._run_job_admission(state, client, config))

        assert client.creates[0].idempotency_key == "job-1.2"
        assert state.jobs["job-1"].admitted_reservation_id == 41

    def test_the_app_ranks_it_alongside_pods_as_one_ask(self, monkeypatch):
        m = _main(monkeypatch)
        obj, _api, _rec = self._pending(m, monkeypatch)
        config = _config(ondemand_delegate_admission=True)
        state = _state()
        _install(state, m, obj, config)
        offered = []

        class Ranked(_Client):
            async def select_ondemand_admissions(self, req):
                offered.extend((c.pod_uid, c.gpu_count) for c in req.candidates)
                return AdmissionSelection(granted=["job-1"], withheld={})

        client = Ranked({"job-1": _lease(42, gpus=6)})
        asyncio.run(m._run_job_admission(state, client, config))

        assert offered == [("job-1", 6)]
        assert state.jobs["job-1"].admitted

    def test_a_failed_unsuspend_gives_the_lease_back_under_a_new_key(self, monkeypatch):
        m = _main(monkeypatch)
        obj, _api, _rec = self._pending(m, monkeypatch, fail=True)
        config = _config()
        state = _state()
        _install(state, m, obj, config)
        client = _Client({"job-1": _lease(43, gpus=6)})

        asyncio.run(m._run_job_admission(state, client, config))

        assert client.cancels == [(43, "controller-revoked")]
        assert state.ondemand_candidates["job-1"].lease_key == "job-1.1"
        assert all(r.id != 43 for r in state.reservations)

    def test_a_refusal_is_told_on_the_job(self, monkeypatch):
        m = _main(monkeypatch)
        obj, _api, rec = self._pending(m, monkeypatch)
        config = _config()
        state = _state()
        _install(state, m, obj, config)
        seen = []

        async def denied(uid, name, namespace, detail, **kwargs):
            seen.append((name, kwargs.get("involved_kind")))

        monkeypatch.setattr(m, "emit_lease_denied_event", denied)
        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert seen == [("train", "Job")]
        assert state.jobs["job-1"].pending

    def test_an_open_booking_that_takes_it_whole_beats_a_lease(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, _rec = self._pending(m, monkeypatch)
        config = _config()
        state = _state(_booking(3, gpus=6))
        _install(state, m, obj, config)
        client = _Client()

        asyncio.run(m._run_job_admission(state, client, config))

        assert client.creates == []
        assert api.patches[0][1]["galends/booking-reference"] == "res-3"

    def test_its_lease_is_cancelled_when_it_finishes(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(44, gpus=6))
        done = _job_obj(mode="on-demand", suspend=False, conditions=[
            SimpleNamespace(type="Complete", status="True"),
        ], annotations={"galends/booking-reference": "res-44"})
        client = _Client()

        asyncio.run(m._handle_job_event(state, client, config, "MODIFIED", done))

        assert client.cancels == [(44, "pod-terminated")]

    @pytest.mark.parametrize("gone,cancels", [(True, [(45, "pod-terminated")]), (False, [])])
    def test_a_deleted_event_gives_the_lease_back_only_if_the_job_is_gone(
        self, monkeypatch, gone, cancels,
    ):
        # A label-filtered watch reports a Job that lost its label as DELETED;
        # that Job still runs, under the lease its pods hold.
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(45, gpus=6))
        obj = _job_obj(mode="on-demand", suspend=False, annotations={
            "galends/booking-reference": "res-45",
        })
        _install(state, m, obj, config)
        unlabelled = _job_obj(mode="on-demand", suspend=False)
        unlabelled.metadata.labels = {}

        async def lookup_job(name, namespace, uid):
            return ("gone", None) if gone else ("present", unlabelled)

        monkeypatch.setattr(m, "lookup_job", lookup_job)
        client = _Client()

        asyncio.run(m._handle_job_event(state, client, config, "DELETED", obj))

        assert client.cancels == cancels
        assert "job-1" not in state.jobs


# ---------------------------------------------------------------------------
# Preempted, evicted and re-linked as a whole
# ---------------------------------------------------------------------------


class TestWholeJob:
    def test_preempting_one_pod_suspends_the_whole_job(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={
            "galends/minimum-runtime-seconds": "60", "galends/booking-reference": "res-9",
        })
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state()
        job = _install(state, m, obj, config)
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}
        pods = [_view("p1", reservation_id=9), _view("p2", reservation_id=9), _view("x", reservation_id=8)]

        gang = m._gang_of(state, pods, pods[0])
        assert {v.uid for v in gang} == {"p1", "p2"}
        asyncio.run(m._preempt_job(state, _Client(), config, job, gang, "Pod preempted to free capacity.", NOW))

        assert api.patches[0][0] is True
        assert rec.deleted == []           # the Job controller stops its pods
        assert rec.events[-1][0] == "JobSuspended"
        assert state.jobs["job-1"].pending

    def test_an_eviction_suspends_the_job_once(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={
            "galends/minimum-runtime-seconds": "60", "galends/booking-reference": "res-9",
        })
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state()
        _install(state, m, obj, config)
        evictions = [
            m._PodEviction(
                pod=SimpleNamespace(uid=uid, name=f"train-{uid}", namespace=USERNAME, job_uid="job-1"),
                reason="cancelled by its owner", event_reason="ReservationCancelled",
                emit=None,
            )
            for uid in ("p1", "p2")
        ]

        asyncio.run(m._execute_evictions(state, evictions, client=_Client(), config=config))

        assert len(api.patches) == 1 and api.patches[0][0] is True
        assert rec.deleted == []

    def test_a_job_moves_to_a_booking_that_takes_it_whole(self):
        old = _booking(9, gpus=4)
        replacement = _booking(10, gpus=4, end=NOW + timedelta(hours=6))
        state = _state(replacement)  # the old one was cancelled (superseded)
        state.jobs["job-1"] = _managed(admitted=9, suspended=False)
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}
        pods = [_view("p1", reservation_id=9), _view("p2", reservation_id=9)]
        del old

        plan = state.plan_job_adoptions(pods, NOW, reservation_ids={9})

        assert [(j.uid, r.id, sorted(v.uid for v in g)) for j, r, g in plan] == [
            ("job-1", 10, ["p1", "p2"]),
        ]

    def test_it_does_not_move_where_only_some_pods_fit(self):
        state = _state(_booking(10, gpus=2))
        state.jobs["job-1"] = _managed(admitted=9, suspended=False)
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}
        pods = [_view("p1", reservation_id=9), _view("p2", reservation_id=9)]
        assert state.plan_job_adoptions(pods, NOW, reservation_ids={9}) == []

    def test_pods_of_a_job_are_never_adopted_or_merged_one_by_one(self):
        state = _state(_booking(10, gpus=4), _lease(9))
        state.jobs["job-1"] = _managed(mode="on-demand", admitted=9, suspended=False)
        state.pod_jobs = {"p1": "job-1"}
        pods = [_view("p1", reservation_id=9)]
        assert state.plan_ondemand_merges(pods, NOW) == []
        assert state.plan_pod_adoptions(pods, NOW + timedelta(hours=2)) == []


class TestQueueAndInterlock:
    def test_a_pinned_pod_whose_reservation_is_gone_is_held_not_rematched(self):
        state = _state(_booking(2))
        gone = _booking(1)
        state.enqueue_pod("p1", "train-p1", USERNAME, GPU_CLASS_LABEL, 2,
                          reservation=gone, job_uid="job-1")
        state.reconcile_queue()
        assert "p1" not in state.task_queue
        assert state.held_job_pods["p1"].job_uid == "job-1"

    def test_a_partial_gang_does_not_pause_the_class(self, monkeypatch):
        m = _main(monkeypatch)
        config = _config()
        state = _state()
        state.jobs["job-1"] = _managed(admitted=1, suspended=False)

        def info(uid, *, node, phase="Running", scheduled_false=False):
            return k8s_client.ToleratedPodInfo(
                namespace=USERNAME, name=f"train-{uid}", uid=uid, gpu_class=GPU_CLASS_LABEL,
                booking_reference="res-1", reservation_id=1, gpu_count=2, phase=phase,
                scheduled_false=scheduled_false, node_name=node, job_uid="job-1",
            )

        snapshot = [info("p1", node="n1"), info("p2", node=None, phase="Pending", scheduled_false=True)]
        m._refresh_node_feasibility(state, config, snapshot, NOW, None, {}, NOW)
        assert GPU_CLASS_LABEL not in state.stuck_holder_gpu_classes


# ---------------------------------------------------------------------------
# What the Kueue comparison found (fixes)
# ---------------------------------------------------------------------------


class TestReconcileMissedDeletes:
    def _known(self, m, state, config, *, seen_minutes_ago=10):
        obj = _job_obj(mode="on-demand", suspend=False, annotations={
            "galends/minimum-runtime-seconds": "600", "galends/usage-group": GROUP_NAME,
            "galends/booking-reference": "res-50",
        })
        job = _install(state, m, obj, config)
        job.seen_at = NOW - timedelta(minutes=seen_minutes_ago)
        return obj

    def test_a_job_deleted_during_a_watch_gap_is_forgotten(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(50, gpus=4))
        self._known(m, state, config)

        async def nothing_listed():
            return []

        async def gone(name, namespace, uid):
            return "gone", None

        monkeypatch.setattr(m, "list_admission_jobs", nothing_listed)
        monkeypatch.setattr(m, "lookup_job", gone)
        client = _Client()
        asyncio.run(m._reconcile_jobs(state, client, config))

        assert "job-1" not in state.jobs
        assert client.cancels == [(50, "pod-terminated")]

    def test_a_job_seen_after_the_list_went_out_is_not_touched(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(50, gpus=4))
        obj = self._known(m, state, config)
        state.jobs["job-1"].seen_at = NOW + timedelta(minutes=5)

        async def nothing_listed():
            return []

        monkeypatch.setattr(m, "list_admission_jobs", nothing_listed)
        asyncio.run(m._reconcile_jobs(state, _Client(), config))
        assert "job-1" in state.jobs
        del obj

    def test_a_job_still_labelled_is_kept(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(50, gpus=4))
        obj = self._known(m, state, config)

        async def nothing_listed():
            return []

        async def present(name, namespace, uid):
            return "present", obj

        monkeypatch.setattr(m, "list_admission_jobs", nothing_listed)
        monkeypatch.setattr(m, "lookup_job", present)
        client = _Client()
        asyncio.run(m._reconcile_jobs(state, client, config))
        assert "job-1" in state.jobs and client.cancels == []


class TestJobNodeClaims:
    def test_an_admitted_jobs_missing_pods_are_claims(self):
        state = _state(_booking(1, gpus=4))
        state.install_node_inventory({GPU_CLASS_LABEL: {"a": 4}}, {})
        state.jobs["job-1"] = _managed(pods=2, gpus=2, admitted=1, suspended=False)
        assert sorted(state.node_claim_sizes(GPU_CLASS_LABEL, None)) == [2, 2]
        # One pod admitted and unbound: one real claim, one virtual.
        state.gpu_pods["p1"] = GpuPod(USERNAME, "train-p1", GPU_CLASS_LABEL, 2)
        state.pod_jobs["p1"] = "job-1"
        assert sorted(state.node_claim_sizes(GPU_CLASS_LABEL, None)) == [2, 2]

    def test_two_jobs_are_not_unsuspended_onto_one_opening(self, monkeypatch):
        m = _main(monkeypatch)
        state = _state(_booking(1, gpus=4))
        # Room for exactly one Job of 2 pods x 2 GPUs.
        state.install_node_inventory({GPU_CLASS_LABEL: {"a": 2, "b": 2}}, {})
        state.jobs["job-1"] = _managed("job-1", pods=2, gpus=2, admitted=1, suspended=False)
        second = _managed("job-2", pods=2, gpus=2)
        fit = m._job_gang_fit(state, second)
        assert fit is not None and not fit.fits_now and fit.ever_fits


class TestOneCandidatePerJob:
    def test_a_jobs_pods_are_offered_as_one_candidate(self):
        from app.controller import BoundaryPreemptionNeed

        state = _state()
        state.jobs["job-1"] = _managed(admitted=9, suspended=False)
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}
        need = BoundaryPreemptionNeed(
            boundary=NOW, phase="A", demand_by_class={GPU_CLASS_LABEL: 1},
            free_by_class={GPU_CLASS_LABEL: 0}, kills_needed_by_class={GPU_CLASS_LABEL: 1},
            candidates_by_class={GPU_CLASS_LABEL: [
                _view("p1", reservation_id=9), _view("p2", reservation_id=9),
                _view("solo", reservation_id=8, gpus=1),
            ]},
        )
        collapsed = state.collapse_job_candidates(need).candidates_by_class[GPU_CLASS_LABEL]
        assert sorted((c.uid, c.gpu_count) for c in collapsed) == [("job-1", 4), ("solo", 1)]

    def test_the_jobs_candidate_stops_all_its_pods(self, monkeypatch):
        m = _main(monkeypatch)
        state = _state()
        state.jobs["job-1"] = _managed(admitted=9, suspended=False)
        state.pod_jobs = {"p1": "job-1", "p2": "job-1"}
        pods = [_view("p1", reservation_id=9), _view("p2", reservation_id=9)]
        candidate = _view("job-1", reservation_id=9, gpus=4)
        assert {v.uid for v in m._gang_of(state, pods, candidate)} == {"p1", "p2"}


class TestRecoveryTimeout:
    def _started(self, m, monkeypatch, *, completions=2, succeeded=0):
        obj = _job_obj(suspend=False, completions=completions, succeeded=succeeded,
                       start_time=NOW - timedelta(hours=1), annotations={
            "galends/minimum-runtime-seconds": "7200",
            "galends/booking-reference": "res-9",
            "galends/started-at": "2026-01-01T00:00:00Z",
        })
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        return obj, api, rec

    def _one_bound(self, state):
        state.gpu_pods = {"p1": GpuPod(USERNAME, "train-p1", GPU_CLASS_LABEL, 2, node_name="n1")}
        state.pod_jobs = {"p1": "job-1"}

    def test_a_started_job_short_of_a_pod_too_long_is_suspended(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, rec = self._started(m, monkeypatch)
        config = _config(job_start_timeout_seconds=600)
        state = _state(_booking(9))
        _install(state, m, obj, config)
        self._one_bound(state)

        asyncio.run(m._run_job_admission(state, _Client(), config))
        assert api.patches == []
        assert state.jobs["job-1"].degraded_since is not None

        state.jobs["job-1"].degraded_since = NOW - timedelta(minutes=11)
        asyncio.run(m._run_job_admission(state, _Client(), config))
        assert api.patches and api.patches[-1][0] is True
        assert "could not be started" in rec.events[-1][2]

    def test_a_work_queue_job_draining_is_not_short(self, monkeypatch):
        m = _main(monkeypatch)
        obj, api, _rec = self._started(m, monkeypatch, completions=None, succeeded=1)
        config = _config(job_start_timeout_seconds=600)
        state = _state(_booking(9))
        _install(state, m, obj, config)
        self._one_bound(state)
        state.jobs["job-1"].degraded_since = NOW - timedelta(hours=1)

        asyncio.run(m._run_job_admission(state, _Client(), config))
        assert api.patches == []
        assert state.jobs["job-1"].degraded_since is None


class TestHoldAndConflict:
    def test_a_job_controlled_by_another_object_is_left_alone(self):
        owned = _job_obj()
        owned.metadata.owner_references = [SimpleNamespace(kind="JobSet", name="js", controller=True)]
        assert k8s_client.job_managed_elsewhere(owned) == "owned"
        by_cron = _job_obj()
        by_cron.metadata.owner_references = [SimpleNamespace(kind="CronJob", name="c", controller=True)]
        assert k8s_client.job_managed_elsewhere(by_cron) is None

    def test_an_ignored_job_is_told_once(self, monkeypatch):
        m = _main(monkeypatch)
        rec = _wire(monkeypatch, m)
        config = _config()
        state = _state()
        owned = _job_obj()
        owned.metadata.owner_references = [SimpleNamespace(kind="JobSet", name="js", controller=True)]
        asyncio.run(m._handle_job_event(state, _Client(), config, "ADDED", owned))
        asyncio.run(m._handle_job_event(state, _Client(), config, "MODIFIED", owned))
        assert [e[0] for e in rec.events] == ["JobIgnored"]
        assert "JobSet js" in rec.events[0][2]

    def test_a_held_job_is_not_admitted(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={
            "galends/minimum-runtime-seconds": "3600", "galends/admission-hold": "true",
        })
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches == []
        assert rec.events[0][0] == "JobHeld"

    def test_holding_a_running_job_suspends_it(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={
            "galends/minimum-runtime-seconds": "3600", "galends/booking-reference": "res-1",
            "galends/admission-hold": "true",
        })
        api = _JobApi(obj)
        _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.patches[-1][0] is True
        assert state.jobs["job-1"].admitted_reservation_id is None

    def test_a_job_suspended_by_something_else_is_held_not_restarted(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(mode="on-demand", suspend=True, annotations={
            "galends/minimum-runtime-seconds": "3600", "galends/usage-group": GROUP_NAME,
            "galends/booking-reference": "res-60",
        })
        api = _JobApi(obj)
        _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_lease(60, gpus=4))
        _install(state, m, obj, config)
        client = _Client()

        asyncio.run(m._run_job_admission(state, client, config))

        suspend, annotations = api.patches[-1]
        assert suspend is True
        assert annotations["galends/admission-hold"] == "true"
        assert client.cancels == [(60, "controller-revoked")]
        # And the next pass leaves it suspended.
        asyncio.run(m._run_job_admission(state, client, config))
        assert len(api.patches) == 1

    def test_the_controller_gives_up_on_a_job_something_keeps_starting(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(suspend=False, annotations={"galends/minimum-runtime-seconds": "60"})
        api = _JobApi(obj)
        rec = _wire(monkeypatch, m, api)
        config = _config()
        state = _state()
        _install(state, m, obj, config)
        for _ in range(3):
            obj.spec.suspend = False   # whatever it is starts it again
            obj.metadata.generation += 1
            state.upsert_job(m._job_view(obj, config))
            asyncio.run(m._run_job_admission(state, _Client(), config))

        assert state.jobs["job-1"].hold == "conflict"
        assert rec.events[-1][0] == "JobAdmissionConflict"
        patches = len(api.patches) + len(api.stamps)
        # Hands off from now on, whatever its suspend says.
        obj.spec.suspend = False
        obj.metadata.generation += 1
        state.upsert_job(m._job_view(obj, config))
        asyncio.run(m._run_job_admission(state, _Client(), config))
        assert len(api.patches) + len(api.stamps) == patches


class TestConditionalPatches:
    def test_each_write_carries_the_version_it_was_decided_on(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj)
        _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.versions == ["1"]

    def test_a_stale_write_is_retried_once_against_a_fresh_read(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj, conflicts=1)
        _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        _install(state, m, obj, config)

        asyncio.run(m._run_job_admission(state, _Client(), config))

        assert api.versions == ["1", "2"]
        assert state.jobs["job-1"].admitted

    def test_a_decision_the_fresh_read_overturns_is_dropped(self, monkeypatch):
        m = _main(monkeypatch)
        obj = _job_obj(annotations={"galends/minimum-runtime-seconds": "3600"})
        api = _JobApi(obj, conflicts=1)
        _wire(monkeypatch, m, api)
        config = _config()
        state = _state(_booking(1, gpus=4))
        job = _install(state, m, obj, config)
        # Meanwhile its owner put it on hold.
        obj.metadata.annotations["galends/admission-hold"] = "true"

        admitted = asyncio.run(m._admit_job(state, config, job, state.reservations[0], NOW))

        assert admitted is False
        assert api.patches == []


class TestHandsOff:
    def test_a_conflict_held_jobs_pods_are_ordinary_pods(self, monkeypatch):
        m = _main(monkeypatch)
        _wire(monkeypatch, m)
        config = _config()
        state = _state(_lease(70, gpus=2))
        obj = _job_obj(suspend=False, annotations={"galends/admission-hold": "conflict"})
        _install(state, m, obj, config)
        pod = _pod("p1", annotations={"galends/booking-reference": "res-70"})
        # Not held for a Job admission that will not come ...
        assert asyncio.run(m._owner_job(state, config, pod)) is None
        # ... and its own per-pod lease is torn down with it, as for any pod.
        client = _Client()
        asyncio.run(m._teardown_ondemand_lease(state, client, pod))
        assert client.cancels == [(70, "pod-terminated")]
