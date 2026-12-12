from svmscale.experiment.jobs import describe, job_key, plan, resolve_n_grid

BASE = {"config_hash": "c", "src_hash": "", "split_part": "test"}


def test_resolve_n_grid_full_and_too_large():
    used, dropped = resolve_n_grid([1000, None, 5000, 80_000, 50_000], pool_size=50_000)
    assert used == [1000, 5000, 50_000]
    assert dropped == [80_000]


def test_key_depends_on_everything_that_changes_the_result():
    k = job_key("c", "", "test", 100, 0)
    assert k == job_key("c", "", "test", 100, 0)
    assert len({k, job_key("c2", "", "test", 100, 0), job_key("c", "s", "test", 100, 0),
                job_key("c", "", "val", 100, 0), job_key("c", "", "test", 200, 0),
                job_key("c", "", "test", 100, 1)}) == 6  # fmt: skip


def test_plan_order_is_n_ascending_with_seeds_interleaved():
    todo, all_jobs = plan(**BASE, n_values=[500, 100], seeds=[0, 1], done=set())
    assert [(j.n_train, j.seed) for j in todo] == [(100, 0), (100, 1), (500, 0), (500, 1)]
    assert todo == all_jobs


def test_plan_skips_done_unless_rerun():
    _, all_jobs = plan(**BASE, n_values=[100, 500], seeds=[0], done=set())
    done = {all_jobs[0].key}
    todo, _ = plan(**BASE, n_values=[100, 500], seeds=[0], done=done)
    assert [j.n_train for j in todo] == [500]
    todo, _ = plan(**BASE, n_values=[100, 500], seeds=[0], done=done, rerun=True)
    assert len(todo) == 2


def test_max_seeds_keeps_the_first_seeds():
    _, all_jobs = plan(**BASE, n_values=[100], seeds=[0, 1, 2, 3, 4], done=set(), max_seeds=3)
    assert [j.seed for j in all_jobs] == [0, 1, 2]


def test_deterministic_model_runs_one_seed_on_the_full_pool():
    _, all_jobs = plan(
        **BASE, n_values=[100, 500], seeds=[0, 1, 2], done=set(), deterministic=True, pool_size=500
    )
    assert [(j.n_train, j.seed) for j in all_jobs] == [(100, 0), (100, 1), (100, 2), (500, 0)]
    _, random_model = plan(**BASE, n_values=[500], seeds=[0, 1, 2], done=set(), pool_size=500)
    assert len(random_model) == 3


def test_describe_marks_states():
    todo, all_jobs = plan(**BASE, n_values=[100, 500], seeds=[0], done=set())
    text = describe(all_jobs, todo[1:])
    assert "skipped" in text and "will run" in text and "Total: 2 jobs, 1 to run." in text
