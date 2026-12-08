"""auto_scope ranks over-limit repositories by relevance and degrades on any workspace shape."""
import gzip
import json
import random
import time
from pathlib import Path

from stateframe import task_row
from stateframe.task_row import AUTO_SCOPE_LIMIT, DECLARE_ALL_LIMIT, auto_scope

FIXTURE = Path(__file__).parent / "fixtures" / "auto_scope_ceiling_case.json.gz"
FILLER = {f"pkg/filler_{index:03d}.py": f"VALUE_{index} = {index}\n" for index in range(DECLARE_ALL_LIMIT + 20)}


def _repo(**files: str) -> dict[str, str]:
    """A synthetic over-limit product: filler plus the given files (keys use __ for /)."""
    product = dict(FILLER)
    product.update({name.replace("__", "/").replace("_dot_", "."): text for name, text in files.items()})
    return product


def test_held_out_case_scopes_the_files_the_task_is_about():
    """Recorded task + public checks + path/size/skeleton of a real 1189-file product tree."""
    with gzip.open(FIXTURE, "rt") as handle:
        data = json.load(handle)
    product = {path: text + "\n#" + "x" * max(0, size - len(text) - 2)
               for path, (size, text) in data["product"].items()}
    scope = auto_scope(data["task"], product, data["checks"])
    assert len(scope) <= AUTO_SCOPE_LIMIT
    assert "src/stateframe/engine/kernel_endpoint_size.py" in scope
    assert "src/stateframe/engine/kernel_working_set_live.py" in scope
    # No scored file over 200 KB outranks a relevant one under 50 KB; a giant the task names by
    # basename (runner.py) is named on purpose and leads like any named file.
    giants = [path for path in scope if len(product[path]) > 200_000
              and path.rsplit("/", 1)[-1] not in data["task"]]
    small = [path for path in scope if len(product[path]) < 50_000]
    for giant in giants:
        assert scope.index(giant) > max(scope.index(path) for path in small[:3])


def test_dotted_module_and_file_name_in_task_rank_first():
    product = _repo(app__billing_dot_py="x = 1\n", app__tax_dot_py="y = 1\n")
    assert auto_scope("Look at app.billing and then tax.py please", product, {})[:2] == [
        "app/billing.py", "app/tax.py"]


def test_check_imports_rank_with_one_hop():
    product = _repo(app__a_dot_py="from app.b import f\n", app__b_dot_py="from app.c import g\n",
                    app__c_dot_py="g = 1\n")
    checks = {"tests/test_a.py": "from app.a import thing\n"}
    assert auto_scope("Something is off.", product, checks) == ["app/a.py", "app/b.py"]


def test_rare_definition_outranks_common_mention():
    product = _repo(core__alpha_dot_py="def reconcile_ledger():\n    pass\n",
                    core__beta_dot_py="# mentions reconcile_ledger once\nx = 1\n")
    scope = auto_scope("The reconcile_ledger routine drops rows.", product, {})
    assert scope[:2] == ["core/alpha.py", "core/beta.py"]


def test_rare_identifier_outweighs_a_widespread_one():
    product = {f"m/f{i:03d}.py": "def widget():\n    pass\n" for i in range(60)}
    product.update(_repo())
    product["m/special.py"] = "def zebra_stripe():\n    pass\n"
    assert auto_scope("Fix widget and zebra_stripe handling.", product, {})[0] == "m/special.py"


def test_size_penalty_ranks_giant_below_small_equal_relevance():
    body = "def quota_guard():\n    pass\n"
    product = _repo(big__giant_dot_py=body + "#" + "x" * 400_000, small__tidy_dot_py=body)
    scope = auto_scope("quota_guard misbehaves", product, {})
    assert scope.index("small/tidy.py") < scope.index("big/giant.py")


def test_giant_file_still_wins_when_far_more_relevant():
    big = ("def quota_guard():\n    pass\ndef refill_bucket():\n    pass\n"
           "def drain_queue():\n    pass\n#" + "x" * 20_000)
    product = _repo(big__giant_dot_py=big, small__tidy_dot_py="def quota_guard():\n    pass\n")
    scope = auto_scope("quota_guard, refill_bucket and drain_queue misbehave", product, {})
    assert scope[0] == "big/giant.py"


def test_zero_signal_files_are_never_chosen():
    assert auto_scope("Make the numbers add up.", _repo(), {}) == []


def test_ties_break_by_path_and_input_order_does_not_matter():
    body = "def tie_breaker_fn():\n    pass\n"
    names = {f"t/{name}.py": body for name in "cab"}
    product = _repo(**{k.replace("/", "__").replace(".py", "_dot_py"): v for k, v in names.items()})
    first = auto_scope("tie_breaker_fn is wrong", product, {})
    items = list(product.items())
    random.Random(7).shuffle(items)
    assert auto_scope("tie_breaker_fn is wrong", dict(items), {}) == first
    assert first[:3] == ["t/a.py", "t/b.py", "t/c.py"]


def test_exact_named_paths_keep_task_order_ahead_of_the_ranking():
    product = _repo(z__last_dot_py="x = 1\n", a__first_dot_py="def needle_fn():\n    pass\n")
    assert auto_scope("Edit z/last.py; needle_fn is broken.", product, {}) == ["z/last.py", "a/first.py"]


def test_broad_check_selection_does_not_steer_but_text_signals_still_do():
    product = _repo(app__a_dot_py="def gadget_fn():\n    pass\n", app__b_dot_py="b = 1\n")
    checks = {f"tests/test_{i}.py": "from app.b import b\n" for i in range(task_row.AUTO_SCOPE_CHECK_LIMIT + 1)}
    assert auto_scope("gadget_fn is wrong", product, checks) == ["app/a.py"]


def test_scope_never_exceeds_the_limit():
    product = _repo(**{f"hot__m{i:02d}_dot_py": "def hot_path_fn():\n    pass\n" for i in range(30)})
    assert len(auto_scope("hot_path_fn is slow", product, {})) == AUTO_SCOPE_LIMIT


# ---- workspace shapes: ranking must degrade, never raise ----

def test_empty_workspace_has_an_empty_scope():
    assert auto_scope("Do the thing in `widget_fn`.", {}, {}) == []


def test_non_code_folder_uses_names_and_content_hits():
    product = {f"notes/n{i:03d}.md": "meeting notes\n" for i in range(DECLARE_ALL_LIMIT + 5)}
    product["notes/q3_pricing_review.md"] = "Pricing review for the Zephyrine rollout\n"
    product["data/rollout.csv"] = "region,Zephyrine,units\n"
    product["blob.bin"] = "Zephyrine\x00\x01\x02"
    scope = auto_scope("Summarize the Zephyrine rollout and the pricing review.", product, {})
    assert "notes/q3_pricing_review.md" in scope and "data/rollout.csv" in scope
    assert "blob.bin" not in scope


def test_polyglot_repo_ranks_without_python_imports():
    product = _repo(web__cart_dot_ts="export function applyCoupon(cart: Cart) {}\n",
                    svc__pay_dot_go="func SettleInvoice(x int) {}\n",
                    ops__deploy_dot_sh="rollback_release() {\n  true\n}\n")
    checks = {"tests/cart.test.ts": "import { applyCoupon } from '../web/cart'\n"}
    scope = auto_scope("applyCoupon, SettleInvoice and rollback_release are wrong", product, checks)
    assert set(scope) == {"web/cart.ts", "svc/pay.go", "ops/deploy.sh"}


def test_no_checks_ranks_from_task_text_alone():
    product = _repo(app__ledger_dot_py="def close_books():\n    pass\n")
    assert auto_scope("close_books never runs", product, {}) == ["app/ledger.py"]


def test_unparseable_checks_and_modules_do_not_raise():
    product = _repo(app__a_dot_py="def broken(:\n", app__b_dot_py="def ok_fn():\n    pass\n")
    checks = {"tests/test_x.py": "def (:\n", "tests/test_y.py": "from app.a import z\n"}
    assert sorted(auto_scope("ok_fn is wrong", product, checks)) == ["app/a.py", "app/b.py"]


def test_binary_and_non_text_values_are_skipped_not_read():
    product = _repo(img__logo_dot_png="\x89PNG\x00\x00 needle_value",
                    app__real_dot_py="needle_value = 1\n")
    product["odd/bytes.dat"] = b"needle_value"  # type: ignore[assignment]
    assert auto_scope("needle_value is wrong", product, {}) == ["app/real.py"]


def test_only_a_bounded_prefix_of_each_file_is_searched():
    far = "#" + "x" * (task_row.RANK_READ_BYTES + 10) + " needle_beyond_prefix\n"
    product = _repo(big__far_dot_py=far, near__hit_dot_py="needle_beyond_prefix = 1\n")
    assert auto_scope("needle_beyond_prefix is wrong", product, {}) == ["near/hit.py"]


def test_ranking_failure_falls_back_to_named_paths(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("unanticipated shape")
    monkeypatch.setattr(task_row, "_rank_scope", boom)
    product = _repo(app__a_dot_py="x = 1\n")
    assert auto_scope("Fix app/a.py and more.", product, {}) == ["app/a.py"]
    assert auto_scope("no paths here", product, {}) == []


def test_5k_files_50mb_ranks_fast():
    product = {}
    for index in range(5000):
        body = f"def fn_{index}():\n    return {index}\n" + "# " + ("lorem ipsum " * 850)
        product[f"src/p{index % 50:02d}/m{index:04d}.py"] = body[:10_000].ljust(10_000, "#")
    product["src/p07/needle_mod.py"] = "def vortex_engine():\n    pass\n"
    assert sum(map(len, product.values())) >= 50_000_000
    started = time.perf_counter()
    scope = auto_scope("vortex_engine crashes on startup", product, {})
    elapsed = time.perf_counter() - started
    assert scope == ["src/p07/needle_mod.py"]
    assert elapsed < 30, f"ranking took {elapsed:.1f}s"
    print(f"5k files / 50 MB ranked in {elapsed:.2f}s")


# ---- review round: basename mentions, prose flood, negated mentions ----

def test_unique_basename_of_a_giant_file_still_leads_the_scope():
    product = _repo(core__runner_dot_py="x = 1\n" + "#" + "y" * 300_000,
                    core__other_dot_py="def alpha_fn():\n    pass\n")
    scope = auto_scope("alpha_fn misbehaves; the budget line in runner.py (~1880) is silent.", product, {})
    assert scope[0] == "core/runner.py" and "core/other.py" in scope


def test_bare_module_stem_names_the_file():
    product = _repo(core__continuation_restart_dot_py="x = 1\n")
    assert auto_scope("Fix continuation_restart so it resumes.", product, {}) == ["core/continuation_restart.py"]


def test_prose_mentions_do_not_swamp_code_when_the_task_points_at_code():
    product = _repo(core__engine_dot_py="def settle_budget():\n    pass\n",
                    docs__guide_dot_md="settle_budget and floor_limit and carry_over explained " * 20,
                    CHANGELOG_dot_md="settle_budget floor_limit carry_over\n" * 50)
    scope = auto_scope("settle_budget, floor_limit and carry_over are wrong in core/engine.py", product, {})
    assert scope == ["core/engine.py"]


def test_prose_still_ranks_in_a_prose_workspace():
    product = {f"notes/n{i:03d}.md": "meeting notes\n" for i in range(DECLARE_ALL_LIMIT + 5)}
    product["notes/plan.md"] = "The quarterly zephyrine budget plan\n"
    assert auto_scope("Update the zephyrine budget plan.", product, {}) == ["notes/plan.md"]


def test_inline_negated_mentions_are_not_boosted():
    product = _repo(core__keep_dot_py="def real_fix():\n    pass\n", core__frozen_dot_py="x = 1\n")
    scope = auto_scope("real_fix is wrong. Do not edit core/frozen.py or frozen.py; never touch frozen.", product, {})
    assert scope == ["core/keep.py"]


def test_negation_heading_blanks_the_list_beneath_it():
    product = _repo(core__keep_dot_py="def real_fix():\n    pass\n", core__frozen_dot_py="x = 1\n",
                    core__locked_dot_py="y = 1\n")
    task = "Fix real_fix.\n\n## Do not\n- Edit frozen.py, core/locked.py\n- Add a switch\n\n## Notes\nSee keep.py"
    assert auto_scope(task, product, {}) == ["core/keep.py"]


def test_negation_does_not_hide_a_later_sentence():
    product = _repo(core__keep_dot_py="x = 1\n")
    assert auto_scope("Do not add a switch. Fix keep.py now.", product, {}) == ["core/keep.py"]
