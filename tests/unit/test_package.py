import importlib
import logging

import pytest

from svmscale.utils.logging import get_logger, setup_logging

SUBPACKAGES = ["data", "models", "experiment", "tracking", "analysis", "utils"]


def test_version():
    import svmscale

    assert svmscale.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name):
    importlib.import_module(f"svmscale.{name}")


def test_setup_logging_is_idempotent(tmp_path):
    setup_logging("INFO")
    setup_logging("DEBUG", log_file=tmp_path / "run.log")
    logger = logging.getLogger("svmscale")
    tagged = [h for h in logger.handlers if getattr(h, "_svmscale_handler", False)]
    assert len(tagged) == 2  # console + file, no duplicates

    get_logger("svmscale.test").info("xin chao")
    for h in tagged:
        h.flush()
    assert "xin chao" in (tmp_path / "run.log").read_text(encoding="utf-8")

    setup_logging("INFO")  # drop the file handler so Windows releases the temp file
