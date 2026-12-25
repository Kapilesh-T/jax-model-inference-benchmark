import csv
import json
import os
import sys

from benchmark import main


def test_cli_reports(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "benchmark.py", "--batch", "2", "--width", "4",
        "--outputs", "2", "--repeats", "3", "--output", str(tmp_path),
    ])
    main()
    result = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / "benchmark.json").read_text()) == result
    with (tmp_path / "benchmark.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["backend"] for row in rows] == ["numpy", "jax_eager", "jax_jit"]
    assert result["shape"] == [2, 4, 2]

    environment = result["environment"]
    assert environment["logical_cpu_count"] == os.cpu_count()
    assert environment["thread_environment"]["XLA_FLAGS"] == os.environ.get("XLA_FLAGS")
    assert environment["jax_matmul_precision"] == "highest"
    if hasattr(os, "sched_getaffinity"):
        assert environment["cpu_affinity"] == sorted(os.sched_getaffinity(0))
        assert environment["available_logical_cpu_count"] == len(os.sched_getaffinity(0))
    else:
        assert environment["cpu_affinity"] is None
        assert environment["available_logical_cpu_count"] is None


def test_cli_rejects_out_of_range_dimensions_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jax-benchmark", "--batch", "0"])
    try:
        main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("invalid dimensions should be rejected")
    captured = capsys.readouterr()
    assert "Dimensions must be between 1 and 2048" in captured.err
    assert "Traceback" not in captured.err


def test_cli_rejects_out_of_range_repeats_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jax-benchmark", "--repeats", "1001"])
    try:
        main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("invalid repeat count should be rejected")
    captured = capsys.readouterr()
    assert "Repeats must be between 1 and 1000" in captured.err
    assert "Traceback" not in captured.err
