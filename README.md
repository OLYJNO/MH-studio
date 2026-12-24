# MH Studio · 动作工坊

本地浏览动作库、预览 GLB 模型、给动作命名、调整材质与物理，以及把模型和动作转换为 GLB 的独立工具。前端使用 Three.js，Python 服务负责本地文件操作和格式转换。

版本更新检查指向 [OLYJNO/MH-studio](https://github.com/OLYJNO/MH-studio)。

## 在 Windows 上运行

准备 Node.js 24、npm 和 Python 3.12+。在仓库根目录用 PowerShell 运行：

```powershell
npm ci
npm run build
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\motion_studio.py
```

默认用系统浏览器打开工坊。「打开模型」默认从 `GLB/` 目录开始，转换结果默认写入同一目录。需要独立窗口时，在同一虚拟环境安装 pywebview；仅启动服务时添加 `--no-window`，在终端打开给出的完整启动地址。地址含会话凭据，请勿分享。

修改 `motion.html` 或 `src/` 后重新运行 `npm run build`。单独检查类型可执行 `npm run typecheck`。设置保存在 `%APPDATA%\MH-studio\app_data`。

## 构建独立 EXE

```powershell
npm ci
npm run build
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller tools\mhw-studio.spec --noconfirm --distpath build\pyi-dist --workpath build\pyi-work
```

输出为 `build\pyi-dist\MH-studio.exe`。PyInstaller 只负责生成 exe；还需要把仓库中的运行资源放到 exe 同目录，组成可移植包：

```powershell
$out = 'build\pyi-dist'
Copy-Item data, icons, list -Destination $out -Recurse -Force
New-Item -ItemType Directory -Force "$out\tools" | Out-Null
Copy-Item tools\texconv -Destination "$out\tools\texconv" -Recurse -Force
New-Item -ItemType Directory -Force "$out\GLB", "$out\MH\MHW", "$out\MH\MHR", "$out\MH\MHWS" | Out-Null
```

`data`、`icons`、`list`、`tools/texconv` 等运行资源按上面的命令随包复制。游戏本体、解包产物和用户转换结果不在仓库中；使用时自备有权使用的模型、贴图和动作库。


## 第三方说明

前端依赖版本见 `package-lock.json`，Python 运行时依赖见 `requirements.txt`。第三方组件遵循各自的许可条款。World 动作解析参考 Strackeror 的 MHW-LMT-Loader，RE 动作解析参考 AniBullet 的 fmt_RE_Motion_Rel.py；MHW chunk 解码格式与密钥表来自 JodoZT 的 MHWNoChunk（MIT）。Mod3-MHW-Importer 的来源见其目录内 README。MHW 环境生物图标来自 [CrimsonNynja/monster-hunter-DB](https://github.com/CrimsonNynja/monster-hunter-DB)（MIT；许可文件在 `icons/mhw/LICENSE-monster-hunter-DB.txt`）；`tools/re_convert/tex` 的 BC 解码器许可文件在该目录中。其余外部工具遵循各自许可。
