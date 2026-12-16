# stable-diffusion.cpp header fixture

`stable-diffusion.h` is `include/stable-diffusion.h` from leejet/stable-diffusion.cpp at the commit
`localm/media/sdcpp/pins.py` names (`COMMIT`), unmodified. It is licensed under the MIT License, copyright (c)
2023 leejet; the licence text is `LICENSE-stable-diffusion.cpp` beside it. Replace it with the header of the new
commit when the pin moves.

`tests/test_confirm_sdcpp_runtime.py` parses it and compares it with the ctypes binding in
`localm/media/sdcpp/_binding.py`, so the binding stays checked against the real header.
