"""Launch lmms-eval with the fake-quant backend (lmms_backend.FakeQuantQwen) registered as qwen_bc_fakeq.

Usage (see run_eval.sh for the full command used in the experiments):
  python run_lmms.py eval --model qwen_bc_fakeq \
      --model_args rot=<path/to/rot.pt>,device=cuda:1,scope=all --tasks seedbench,... --output_path <dir>
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODEL_ID = "qwen_bc_fakeq"


def register_backend():
    from lmms_eval.models import MODEL_REGISTRY_V2
    from lmms_eval.models.registry_v2 import ModelManifest

    MODEL_REGISTRY_V2.register_manifest(ModelManifest(model_id=MODEL_ID,
                                                      simple_class_path="lmms_backend.FakeQuantQwen"))


def main():
    register_backend()
    from lmms_eval.cli.dispatch import main as lmms_main

    lmms_main()


if __name__ == "__main__":
    sys.exit(main())
