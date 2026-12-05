"""Construction failures stay in the journal while reached product reds remain pending."""
from __future__ import annotations

import hashlib

import pytest
from kernel_witness_execution import execute_current, pending_product_reds
from test_witness_execution import Journal


@pytest.fixture(params=("off", "on"))
def run_witness(tmp_path, monkeypatch, request):
    monkeypatch.setenv("STATEFRAME_WITNESS_DECOUPLED", request.param)
    monkeypatch.setenv("STATEFRAME_SPEC_WITNESSES", "on")
    monkeypatch.setenv("STATEFRAME_SPEC_OBLIGATIONS", "off")
    monkeypatch.setenv("STATEFRAME_WITNESS_EXECUTION", "on")
    path = "tests/_witness/test_W_O1.py"
    witness = tmp_path / path
    witness.parent.mkdir(parents=True)
    (tmp_path / "sample.py").write_text(
        "def result(*, required):\n"
        "    raise TypeError('raised inside product')\n"
        "\n"
        "def use(callback):\n"
        "    return callback()\n"
        "\n"
        "class Item:\n"
        "    def __init__(self, value):\n"
        "        self.value = value\n",
        encoding="utf-8",
    )

    def run(source):
        data = source.encode()
        witness.write_bytes(data)
        state = {"blind_witnesses": {"O1": {
            "path": path, "sha256": hashlib.sha256(data).hexdigest(), "status": "authored",
        }}}
        journal = Journal()
        verdict, = execute_current(tmp_path, state, journal)
        events = [fields for kind, fields in journal.events if kind == "witness_construction_error"]
        return verdict, events, pending_product_reds(state)

    return run


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source", "error_type", "message"), [
    pytest.param(
        "from sample import result\ndef test_O1_behavior():\n    result()\n",
        "TypeError", "required", id="wrong-call-signature",
    ),
    pytest.param(
        "from sample import use\n"
        "def callback():\n    raise TypeError('raised inside witness callback')\n"
        "def test_O1_behavior():\n    use(callback)\n",
        "TypeError", "raised inside witness callback", id="witness-callback-after-product-frame",
    ),
    pytest.param(
        "from sample import missing\ndef test_O1_behavior():\n    assert missing\n",
        "ImportError", "cannot import name 'missing'", id="module-import",
    ),
    pytest.param(
        "def test_O1_behavior(:\n    assert True\n",
        "SyntaxError", "invalid syntax", id="collect-syntax",
    ),
    pytest.param(
        "raise NameError('failed module setup') from RuntimeError('earlier error')\n"
        "def test_O1_behavior():\n    assert True\n",
        "NameError", "failed module setup", id="collect-explicit-exception-cause",
    ),
    pytest.param(
        "def test_O1_behavior():\n    assert missing\n",
        "NameError", "name 'missing' is not defined", id="witness-name-error",
    ),
    pytest.param(
        "def test_O1_behavior(missing_fixture):\n    assert missing_fixture\n",
        "FixtureLookupError", "missing_fixture", id="missing-fixture",
    ),
    pytest.param(
        "import pytest\nfrom sample import result\n"
        "@pytest.fixture\ndef value():\n    return result(required=True)\n"
        "def test_O1_behavior(value):\n    assert value\n",
        "TypeError", "raised inside product", id="fixture-fails-before-body",
    ),
    pytest.param(
        "import pytest\nfrom sample import Item, result\n"
        "@pytest.fixture\ndef cleanup():\n    yield\n    result(required=True)\n"
        "def test_O1_behavior(cleanup):\n    Item()\n",
        "TypeError", "missing 1 required positional argument", id="wrong-constructor-before-cleanup-error",
    ),
    pytest.param(
        "import unittest\n"
        "class TestWitness(unittest.TestCase):\n"
        "    def setUp(self):\n        raise AssertionError('failed setup')\n"
        "    def test_O1_behavior(self):\n        assert True\n",
        "AssertionError", "failed setup", id="unittest-setup-in-call-phase",
    ),
])
def test_construction_error_is_journaled_and_excluded_from_pending_reds(
    run_witness, source, error_type, message,
):
    verdict, events, pending = run_witness(source)
    assert verdict.outcome == "setup_error"
    assert verdict.observation.startswith(f"construction: {error_type}: ")
    assert message in verdict.observation
    assert events == [{
        "obligation_id": "O1",
        "node_id": verdict.node_id,
        "revision": verdict.revision,
        "error_type": error_type,
        "producer": "kernel_witness_execution",
        "dispatch": False,
    }]
    assert pending == ()


@pytest.mark.host_sandbox
@pytest.mark.parametrize(("source", "observation"), [
    pytest.param(
        "from sample import result\ndef test_O1_behavior():\n    result(required=True)\n",
        "TypeError: raised inside product [sample.py:2 in result]", id="product-type-error",
    ),
    pytest.param(
        "def test_O1_behavior():\n    assert False, 'failed behavior'\n",
        "AssertionError: failed behavior assert False", id="witness-assertion",
    ),
])
def test_product_red_observation_and_delivery_are_preserved(run_witness, source, observation):
    verdict, events, pending = run_witness(source)
    assert verdict.outcome == "product_red"
    assert verdict.observation == observation
    assert events == []
    assert pending == (verdict,)
