import sys
import pytest
import torch

@pytest.fixture
def run_main(tmp_path, monkeypatch):
    # a training script's main() in-process (no interpreter/torch start-up), in tmp_path, with argv
    monkeypatch.chdir(tmp_path)
    n = torch.get_num_threads()
    def run(mod, *argv):
        monkeypatch.setattr(sys, 'argv', [mod.__file__, *map(str, argv)])
        return mod.main()
    yield run
    torch.set_num_threads(n)
