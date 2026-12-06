"""Fast checks of the dependency and package-discovery contract."""

from pathlib import Path
import tomllib

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from setuptools import find_packages


ROOT = Path(__file__).resolve().parents[1]


def metadata():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)


def test_dependency_groups_are_valid_and_do_not_install_self():
    project = metadata()["project"]
    groups = [project["dependencies"], *project["optional-dependencies"].values()]
    for group in groups:
        names = []
        for raw in group:
            requirement = Requirement(raw)
            assert requirement.name.lower() not in {"prot", "causalit"}
            assert requirement.url is None
            names.append(requirement.name.lower())
        assert len(names) == len(set(names))
    core = {Requirement(raw).name.lower() for raw in project["dependencies"]}
    assert {"torch", "pytorch-lightning", "matplotlib", "numpy"} <= core
    assert not {"dagma", "causal-learn", "ipykernel", "pytest", "torchvision"} & core


def test_python_and_torch_baselines_allow_existing_targets():
    project = metadata()["project"]
    versions = SpecifierSet(project["requires-python"])
    assert "3.11.6" in versions
    assert "3.13.14" in versions
    assert "3.8" not in versions
    torch = next(Requirement(raw) for raw in project["dependencies"]
                 if Requirement(raw).name == "torch")
    assert "2.9.0+cu126" in torch.specifier
    assert "2.9.0+cpu" in torch.specifier


def test_package_discovery_is_limited_to_project_packages():
    config = metadata()["tool"]["setuptools"]["packages"]["find"]
    packages = find_packages(where=str(ROOT), include=config["include"])
    assert {"causaliT", "scm_ds", "causaliT.training"} <= set(packages)
    assert len(packages) == len(set(packages))
    assert all(name == "scm_ds" or name.startswith("scm_ds.")
               or name == "causaliT" or name.startswith("causaliT.")
               for name in packages)


def test_requirements_delegates_to_project_metadata():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line and not line.startswith("#")] == ["-e ."]