# TransAI Android arm64-v8a 构建说明

本文记录 `tts-tavref-v192` 任务对应的 Android Sherpa 构建流程。远程执行通过 JumpServer，不使用旧的直连 SSH/SCP。

## 远程主机与访问

远程资产：`w-7f32-210` / `10.68.87.210`

Windows 侧命令：

```powershell
conda run -n base python D:\tools\developer-jms\jms_exec.py --list
conda run -n base python D:\tools\developer-jms\jms_exec.py --host 10.68.87.210 --timeout 300 --cmd "<远程命令>"
```

凭据位于本机 `C:\Users\admin\.config\jms\jms.conf`，不要读取、打印或提交该文件。

远程仓库：

```text
/speech_store/jimmy/k2_origin/sherpa-onnx
```

任务分支和提交必须先核对：

```bash
git -c safe.directory=/speech_store/jimmy/k2_origin/sherpa-onnx \
  -C /speech_store/jimmy/k2_origin/sherpa-onnx rev-parse tts-tavref-v192
```

本任务分支提交：

```text
6b738d92a4ba07b21061f5765eb350d64df5e5e5
```

## Android arm64-v8a 构建

在远程仓库中切换到已核对的 `tts-tavref-v192`，确认 `HEAD` 等于上述提交且工作区干净。使用固定构建脚本：

```bash
cd /speech_store/jimmy/k2_origin/sherpa-onnx
export ANDROID_NDK=/speech_store/jimmy/android/android-ndk-r28c
./build-android-transai-arm64-v8a.sh
```

脚本固定开启：

- `BUILD_SHARED_LIBS=ON`
- `SHERPA_ONNX_ENABLE_TTS=ON`
- `SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=ON`
- `SHERPA_ONNX_ENABLE_C_API=ON`
- `SHERPA_ONNX_ENABLE_MALI_G720=ON`
- `SHERPA_ONNX_ANDROID_PLATFORM=android-21`

标准构建目录：

```text
/speech_store/jimmy/k2_origin/sherpa-onnx/build-android-arm64-v8a
```

构建完成后检查：

```bash
lib=/speech_store/jimmy/k2_origin/sherpa-onnx/build-android-arm64-v8a/install/lib
header=/speech_store/jimmy/k2_origin/sherpa-onnx/sherpa-onnx/c-api/c-api.h
find "$lib" -maxdepth 1 -type f -name '*.so' -print | sort
sha256sum "$lib"/*.so "$header"
```

只发布实际使用的库。Agent SDK 使用 `libsherpa-onnx-c-api.so`，不要集成 `libsherpa-onnx-cxx-api.so` 或 `libsherpa-onnx-jni.so`。

## 大文件取回

JumpServer CLI 主要提供 PTY 命令执行。大文件通过远程 gzip、`split -b 512k` 分块，再使用独立传输脚本通过 JumpServer 逐块 base64 取回；取回后必须校验本地 SHA-256 与远程 SHA-256 一致。禁止回退到直连 SCP。

## 失败处理

如果提交、分支、工作区、NDK、构建目录、构建脚本或产物校验不一致，停止操作并保留原始错误。不要删除其他构建目录，不要强推，不要覆盖远程工作区。
