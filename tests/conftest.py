import os, sys, subprocess
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# fresh interpreter (the script's Pool forks before any torch work); the warm start's 7000 fit steps -> 50 per phase
CAPPED = "import {m}; f = {m}.fit; {m}.fit = lambda net, X, y, steps, *a: f(net, X, y, min(steps, 50), *a); {m}.main()"

@pytest.fixture
def train(tmp_path):
    # a training script's main() in a subprocess in tmp_path -> CompletedProcess
    return lambda mod, *argv: subprocess.run([sys.executable, '-c', CAPPED.format(m=mod), *map(str, argv)], cwd=tmp_path,
                                             capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': ROOT})

@pytest.fixture
def run_main(tmp_path, monkeypatch):
    # a script's main() in-process, in tmp_path, with argv: only for paths that exit before any Pool / torch work
    monkeypatch.chdir(tmp_path)
    n = torch.get_num_threads()
    def run(mod, *argv):
        monkeypatch.setattr(sys, 'argv', [mod.__file__, *map(str, argv)])
        return mod.main()
    yield run
    torch.set_num_threads(n)
