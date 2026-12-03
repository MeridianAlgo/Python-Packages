"""Tests for show_versions and the CLI entry points added in 7.4."""

import os
import subprocess
import sys

import pytest

os.environ["MERIDIANALGO_QUIET"] = "1"

import meridianalgo as ma
from meridianalgo.cli import main


class TestShowVersions:
    def test_as_dict(self):
        info = ma.show_versions(as_dict=True)
        assert set(info) == {"system", "core", "optional"}
        assert info["system"]["meridianalgo"] == ma.__version__
        assert info["core"]["numpy"] is not None
        assert info["core"]["pandas"] is not None

    def test_prints(self, capsys):
        assert ma.show_versions() is None
        out = capsys.readouterr().out
        assert "System" in out and "numpy" in out and ma.__version__ in out

    def test_get_versions_matches(self):
        assert ma.get_versions()["system"]["meridianalgo"] == ma.__version__


class TestCLI:
    def test_versions_command(self, capsys):
        main(["versions"])
        assert "Core dependencies" in capsys.readouterr().out

    def test_version_flag_includes_number(self, capsys):
        with pytest.raises(SystemExit):
            main(["--version"])
        assert ma.__version__ in capsys.readouterr().out

    def test_demo_runs(self, capsys):
        main(["demo"])
        out = capsys.readouterr().out
        assert "HRP Weights" in out
        assert "Sharpe Ratio" in out

    def test_no_command_prints_help(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main([])
        assert exc.value.code == 0
        assert "usage" in capsys.readouterr().out.lower()

    def test_python_dash_m(self):
        out = subprocess.run(
            [sys.executable, "-m", "meridianalgo", "version"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert ma.__version__ in out.stdout


class TestPublicAPI:
    def test_every_name_in_all_resolves(self):
        broken = []
        for name in ma.__all__:
            try:
                getattr(ma, name)
            except ImportError:
                # Needs an optional extra that is not installed. That is allowed.
                continue
            except Exception as exc:  # noqa: BLE001
                broken.append((name, repr(exc)))
        assert not broken, broken

    def test_version_matches_metadata(self):
        from importlib import metadata

        try:
            installed = metadata.version("meridianalgo")
        except metadata.PackageNotFoundError:
            pytest.skip("package not installed")
        assert installed == ma.__version__

    def test_unknown_attribute(self):
        with pytest.raises(AttributeError):
            ma.this_does_not_exist  # noqa: B018
