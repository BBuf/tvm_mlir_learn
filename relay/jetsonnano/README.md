## Running the legacy video detector

On a Nano with the matching historical TVM graph runtime, run `python3 jetson_detect_video.py --artifacts /path/to/your/trusted/build --video /path/to/clip.mp4` in this directory. Add `--labels /path/to/coco.names` to display detections. The runtime loads the compiled shared library from the supplied directory. Build artifacts for the same architecture and TVM runtime as the device.

Original Jetson Nano boards reach the end of the JetPack 4 line at 4.6.6 (L4T 32.7.6). The modern TVM wheel examples in this repository were tested on a separate CPU host. This pipeline still uses the historical Relay graph runtime and YOLO decoder. Single-frame clips have one timed read; an empty or unreadable clip exits with a diagnostic. [NVIDIA release notice](https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-4-with-the-release-of-jetpack-4-6-6/314300) · [NVIDIA JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive) · [Original author’s tutorial](https://zhuanlan.zhihu.com/p/95742125)

# Jetbot(Jetson Nano) Example(Origin Code forked from https://github.com/irvingzhang0512/tvm_tests)

## 1. Overview
+ Environments: Server and Jetbot(Jetson Nano).
+ Target: use TVM-DarkNet to detect videos on Jetbot.
+ Features:
  + [x] Server rpc auto-tuning.
  + [x] Server cross compilation
  + [x] Server libs/graphs/params exports.
  + [x] Jetbot videos detection. 
+ For more information, please check my [notes](https://zhuanlan.zhihu.com/p/95742125)


## 2. Scripts
+ `server_rpc_tune.py`: use Server CPU and RPC to auto-tune Jetbot.
+ `server_cross_compile.py`: cross compile and export libs/graphs/params on Server.
+ `jetson_detect_video.py`: run detection on Jetbot.
+ `deploy_model_on_jetsonnano.py`: run resnet18 on Jetbot. (Local Run, Not RPC)

## 3. requirements
```
mxnet
```