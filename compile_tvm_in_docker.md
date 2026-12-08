# Build Apache TVM with an LLVM CPU target

The Relay examples under `relay/` document the 0.8 generation. For the current
operator codegen example, the release checked on December 8, 2026 was
`v0.27.0.post1` (`7b5acb32bd271342a24130f4ef439ff6c2e52c6c`, published
September 29). Its wheel exposes `tvm.tirx`, `tvm.s_tir` and Relax.
Apache's November TIRx article describes work that continues independently
of this release. [Release](https://github.com/apache/tvm/releases/tag/v0.27.0.post1) · [TIRx design](https://tvm.apache.org/2026/11/03/rethinking-abstractions-in-the-agentic-era)

## Try the wheel first

From this repository's root, using a supported Python 3.11 environment:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'apache-tvm==0.27.0.post1' numpy
python -c 'import tvm; print(tvm.__version__, tvm.__file__, tvm.runtime.enabled("llvm"))'
python codegen/op_build.py --shape 5 7 3
```

Expect the last line to report a verified product. The script invokes the
compiled function and checks all 15 output values. Printing an IRModule only
tests the frontend.

## Build from source inside a disposable container

Start the shell on a host with Docker. The CPU path also works on a machine
without an NVIDIA runtime.

```sh
docker run --rm -it ubuntu:24.04 bash
```

Inside the container, use an independent clone and virtual environment:

```sh
apt-get update
apt-get install -y ca-certificates git build-essential cmake ninja-build llvm-dev libzstd-dev python3-dev python3-venv
git clone --recursive --branch v0.27.0.post1 --depth 1 https://github.com/apache/tvm.git /src/tvm
cd /src/tvm
test "$(git rev-parse HEAD)" = 7b5acb32bd271342a24130f4ef439ff6c2e52c6c
python3 -m venv /tmp/tvm-env
. /tmp/tvm-env/bin/activate
python -m pip install ./3rdparty/tvm-ffi
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_LLVM="$(command -v llvm-config)"
cmake --build build --parallel 2
export TVM_LIBRARY_PATH="$PWD/build"
python -m pip install -e .
cd /tmp
python -c 'import tvm; print(tvm.__version__, tvm.__file__); assert tvm.runtime.enabled("llvm")'
```

If import selects a different source tree, compare `tvm.__file__` and
`python -m pip show apache-tvm` in the same shell. If LLVM is disabled,
inspect `/src/tvm/build/CMakeCache.txt` for `USE_LLVM` and check the configured
`llvm-config --version`. A successful import and an enabled target test
different parts of the installation. [Release build guide](https://github.com/apache/tvm/blob/v0.27.0.post1/docs/install/from_source.rst)
