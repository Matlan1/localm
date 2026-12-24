# localm-llama-runtime

This small package holds the llama.cpp libraries that LocaLM loads to run GGUF models. It keeps them inside LocaLM's own Python
environment.

In the repository, `localm_llama_runtime/lib/` is empty. The libraries depend on your system and graphics card, so `localm setup-llama`
puts them there:

```bash
localm setup-llama                       # find the card and download the matching build
localm setup-llama --from BUILD_DIR      # copy the libraries of your own llama.cpp build
localm setup-llama --url ARCHIVE_URL     # download a certain build
```

After that, `lib/` holds `llama.dll` and `ggml-*.dll` on Windows, or the `.so` files on Linux and the `.dylib` files on macOS. A
GPU build can add the libraries of its vendor. The llama.cpp programs, such as `llama-server`, are not copied.

Never commit these files. They are large, fit only one kind of computer, and have their own licenses.

## Which libraries LocaLM loads

LocaLM takes the first of these that contains the library:

1. The environment variable `LLAMA_CPP_LIB`
2. The setting `binary_dir`
3. This package

For AMD it also looks for ROCm libraries in the `rocm-sdk` packages of the environment, and on Linux in `/opt/rocm`.

More: [graphics cards](../docs/gpu-setup.md) and [the llama.cpp binding](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md).
