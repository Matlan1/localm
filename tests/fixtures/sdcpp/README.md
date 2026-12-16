# stable-diffusion.cpp header fixture

`sdcpp-include-c48ce01.h` is `include/stable-diffusion.h` from leejet/stable-diffusion.cpp at
commit c48ce01, licensed under the MIT License, copyright (c) 2023 leejet; the licence text
is `LICENSE-stable-diffusion.cpp` beside it. It is unmodified.

`tests/test_confirm_sdcpp_runtime.py` parses it and compares it with the ctypes binding in
`localm/media/sdcpp/_binding.py`, so the binding stays checked against the real header.
