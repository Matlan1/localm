"""ACE-Step v1 model definitions, vendored for the native ACE-Step v1 engine.

Source: https://github.com/ACE-Music/ACE-Music-V1-Flash, directory
acemusic/backend/step10/ (Apache-2.0). Those files are inference modules the
ACE-Music authors adapted from the ACE-Step repository
(https://github.com/ace-step/ACE-Step) at revision
74121a5d8a9af2fd651ba70869e78868442f6329.

The three scheduler files (scheduling_euler.py, scheduling_heun.py,
scheduling_pingpong.py) are acestep/schedulers/scheduling_flow_match_*.py of that same
repository at that revision, unchanged apart from the file names.

Copyright 2024 The HuggingFace Team (ace_step_transformer.py, attention.py,
customer_attention_processor.py, scheduling_*.py); Copyright 2025 Timedomain Inc. and stepfun
(the ACE-Step project). The license text is LICENSE.ace-step in this directory.

Changes in localm: none to the Python files beyond what they already carry; the
four configs in configs/ are the config.json files of the ACE-Step v1 model
folders (transformer, DCAE, vocoder, UMT5) and vocab.json is the lyric
vocabulary shipped with the step10 files.
"""
