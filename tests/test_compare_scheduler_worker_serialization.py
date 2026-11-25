"""Worker serialization check using the CUDA-enabled LPServe environment."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class WorkerSerializationTest(unittest.TestCase):
    """The reused worker observation helpers load in a fresh interpreter
    that cannot import the script modules, only when pickled by value."""

    DUMP = (
        "import sys; sys.path[:0] = ['{root}', '{root}/scripts']\n"
        "import compare_scheduler_gpu as d\n"
        "from ray import cloudpickle\n"
        "cls = d.adapted.build_worker_class()\n"
        "open('{tmp}/by_reference.pkl', 'wb').write(cloudpickle.dumps(cls))\n"
        "d.register_worker_helpers_by_value()\n"
        "open('{tmp}/by_value.pkl', 'wb').write(cloudpickle.dumps(cls))\n"
        "print('ray started:', __import__('ray').is_initialized())\n")
    LOAD = (
        "import importlib.util, pickle, sys; sys.path.insert(0, '{root}')\n"
        "assert importlib.util.find_spec('check_adapted_vllm_gpu') is None\n"
        "try:\n"
        "    pickle.load(open('{tmp}/by_reference.pkl', 'rb'))\n"
        "    print('by_reference: loaded')\n"
        "except ModuleNotFoundError as e:\n"
        "    print('by_reference:', e.name)\n"
        "cls = pickle.load(open('{tmp}/by_value.pkl', 'rb'))\n"
        "from sarathi.config import AdaptedVLLMSchedulerConfig, CacheConfig\n"
        "from sarathi.core.datatypes.sampling_params import SamplingParams\n"
        "from sarathi.core.datatypes.sequence import Sequence\n"
        "from sarathi.core.sequence_manager.worker_sequence_manager import "
        "WorkerSequenceManager\n"
        "g = cls.validation_state.__globals__\n"
        "cache = CacheConfig(block_size=16, gpu_memory_utilization=0.5)\n"
        "cache.num_gpu_blocks = 8\n"
        "manager = WorkerSequenceManager(cache, "
        "AdaptedVLLMSchedulerConfig(2, 32, 1, 8))\n"
        "ops = []\n"
        "cls.init_cache_engine.__globals__['instrument_block_manager']("
        "manager.block_manager, ops)\n"
        "seq = Sequence(0, None, [1, 2, 3], 16, 2, 0.0, SamplingParams())\n"
        "manager.add_seq(seq); manager.block_manager.allocate(seq)\n"
        "state = g['worker_validation_state'](manager, ops)\n"
        "print('by_value:', cls.__name__, [o[:2] for o in state['block_ops']],"
        " state['free_blocks'], 'check_adapted_vllm_gpu' in sys.modules)\n")

    def test_worker_helpers_pickle_by_value(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as tmp:
            fmt = dict(root=REPO_ROOT, tmp=tmp)
            dump = subprocess.run(
                [sys.executable, "-B", "-c", self.DUMP.format(**fmt)],
                cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(dump.returncode, 0, dump.stderr)
            self.assertIn("ray started: False", dump.stdout)
            load = subprocess.run(
                [sys.executable, "-B", "-c", self.LOAD.format(**fmt)],
                cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(load.returncode, 0, load.stderr)
        self.assertIn("by_reference: check_adapted_vllm_gpu", load.stdout)
        self.assertIn("by_value: ValidationWorker [['allocate', 0]] 7 False",
                      load.stdout)


if __name__ == "__main__":
    unittest.main()
