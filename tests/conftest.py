"""What the tests keep of the library goes in a folder of their own, never beside the user's books."""

import pytest


@pytest.fixture(autouse=True)
def _library_of_its_own(tmp_path_factory, monkeypatch):
    from melampo.memory import library_files, library_memory

    folder = tmp_path_factory.mktemp("library")
    monkeypatch.setattr(library_files, "CACHE", folder / "cache")
    monkeypatch.setattr(library_memory, "MEMORY", folder / "memory.sqlite")
