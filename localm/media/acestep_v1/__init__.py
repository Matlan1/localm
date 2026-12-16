# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native ACE-Step v1 music engine on torch.

The model classes are vendored in ``vendor/``; the rest of this package is the
weights split, text conditioning, sampler, decode and the spawn worker that runs
them. Nothing here imports torch at module import time.
"""


class V1Error(RuntimeError):
    """The ACE-Step v1 engine cannot run or a job failed; the message is shown to the user."""


class V1Cancelled(Exception):
    """The job was cancelled."""


class V1BudgetRefused(V1Error):
    """The card has too little free memory for the job."""


INSTALL_STEP = ("add PyTorch and the Hugging Face packages first, as docs/gpu-setup.md "
                "describes under \"HuggingFace Transformers (PyTorch)\"")
