"""Keeps the chart's admission policy in step with the controller it protects.

The policy (``helm/gpu-reservation-controller/templates/admission-policy.yaml``)
names, in CEL, the toleration the controller adds and the ``galends/``
annotations a pod's author may write; every other ``galends/`` annotation on a
pod is the controller's record and is protected.  Both lists are the
controller's to define, so a new job-input annotation added to the code but not
to the policy would be refused for every pod on a cluster running it, and a
renamed toleration key would leave the real one unprotected.  These tests read
the template and compare.

What the CEL actually does is checked against a real API server by
``scripts/check_admission_policy.sh`` (the ``admission-policy`` job in
``.github/workflows/docker.yml``); the suite cannot do that, since it also runs
in the Dockerfile's ``test`` stage, which has neither helm nor a cluster.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from app.controller import TOLERATION_KEY
from app.k8s_client import (
    GALENDS_PREFIX,
    MIN_RUNTIME_ANNOTATION,
    RUNTIME_GUARANTEE_ANNOTATION,
    USAGE_GROUP_ANNOTATION,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHART_DIR = REPO_ROOT / "helm" / "gpu-reservation-controller"
POLICY = CHART_DIR / "templates" / "admission-policy.yaml"
VALUES = CHART_DIR / "values.yaml"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docker.yml"

# The annotations a pod's author writes (docs/POD-ANNOTATIONS.md §3).
POD_INPUT_ANNOTATIONS = {
    MIN_RUNTIME_ANNOTATION, RUNTIME_GUARANTEE_ANNOTATION, USAGE_GROUP_ANNOTATION,
}


@pytest.fixture(scope="module")
def template() -> str:
    return POLICY.read_text()


def _variable(template: str, name: str) -> str:
    """The expression of the policy variable *name* (a folded block scalar)."""
    match = re.search(
        rf"- name: {re.escape(name)}\n\s+expression: >-\n(?P<body>(?:\s{{8,}}.*\n)+)",
        template,
    )
    assert match, f"policy variable {name!r} not found"
    return match.group("body")


def test_the_input_annotations_are_the_controllers(template: str) -> None:
    keys = set(re.findall(r"'(galends/[^']+)'", _variable(template, "inputKeys")))
    assert keys == POD_INPUT_ANNOTATIONS, (
        "the policy's inputKeys must list exactly the pod job-input annotations "
        "app/k8s_client.py reads; any other galends/ key is refused"
    )


def test_it_protects_the_controllers_whole_prefix(template: str) -> None:
    for name in ("recorded", "oldRecorded"):
        assert f"k.startsWith('{GALENDS_PREFIX}')" in _variable(template, name)


def test_the_toleration_is_the_controllers(template: str) -> None:
    for name in ("reservationTolerations", "oldReservationTolerations"):
        keys = set(re.findall(r"t\.key == '([^']+)'", _variable(template, name)))
        assert keys == {TOLERATION_KEY}


def test_the_controller_is_exempt_by_its_own_service_account(template: str) -> None:
    # Named through the chart's helper, so a renamed or pre-existing
    # ServiceAccount (serviceAccount.name) is the one exempted.
    assert 'include "gpu-reservation-controller.serviceAccountName" .' in template
    assert "system:serviceaccount:%s:%s" in template
    assert ".Release.Namespace" in template


def test_it_is_off_by_default_and_reports_before_it_refuses() -> None:
    values = yaml.safe_load(VALUES.read_text())["admissionPolicy"]
    assert values["enabled"] is False
    # Turning it on must not start refusing pods before anyone has seen what
    # it would refuse: node agents tolerating every taint are the usual casualty.
    assert values["validationActions"] == ["Warn", "Audit"]
    assert {"kube-system", "kube-public", "kube-node-lease"} <= set(values["exemptNamespaces"])
    assert values["denyNodeName"] is True


def test_ci_checks_it_against_a_real_api_server() -> None:
    workflow = WORKFLOW.read_text()
    assert "scripts/check_admission_policy.sh" in workflow
    assert "admissionPolicy.validationActions={Deny}" in workflow
