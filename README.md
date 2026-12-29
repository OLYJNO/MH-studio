# MH Studio · 动作工坊

在 Windows 上浏览《怪物猎人》模型与动作，从游戏资源中选取一只怪物，解包并转换为 GLB。支持 World（MHW）、Rise（MHR）和 Wilds（MHWS）。

**[下载最新正式版 · Windows x64](https://github.com/OLYJNO/MH-studio/releases/latest)**　·　[查看历史版本](https://github.com/OLYJNO/MH-studio/releases)　·　[跳到图文教程](#图文教程)

## 下载与安装

1. 打开上方的**下载最新正式版**，或在仓库首页点 **Releases**，进入标有 **Latest** 的版本。
2. 滚动到页面底部，展开 **Assets**，点击文件名以 **-win-x64.zip** 结尾的压缩包。版本号会随更新变化。
3. 将 ZIP **完整解压**到有写入权限的文件夹，打开其中的 MH-studio 目录，双击 **MH-studio.exe**。同级的 data、icons、list、tools 文件夹请一并保留。

| Assets 中的文件 | 用途 |
| --- | --- |
| **`MH-studio-v版本号-win-x64.zip`** | **下载这一项**，包含 Windows 程序和运行资源 |
| Source code (zip) / Source code (tar.gz) | 供开发者使用的源代码，不含打包好的 EXE |

如需核对下载完整性，可在发行说明末尾展开「SHA256 校验值」，与 PowerShell 命令 `Get-FileHash .\MH-studio-v0.1.2-win-x64.zip -Algorithm SHA256` 的结果比较。请将文件名换成实际下载的文件名。

使用发行版无需安装 Node.js、npm 或 Python。若找不到 EXE，请先确认下载的是发行附件。仓库首页 **Code → Download ZIP** 下载的是源码。

工坊优先打开独立窗口，原生窗口不可用时会尝试系统默认浏览器。若两种方式都无法启动，请检查默认浏览器设置和 Microsoft Edge WebView2 运行时。

## 图文教程

### 从按怪物解包到预览模型

以 **MHR《怪物猎人：崛起》黑蚀龙（em071）** 为例，下面会生成一个带两段示例动作的 em071.glb。请准备自己有权使用的游戏资源。截图使用 v0.1.2 界面，路径仅作示例，不同版本的按钮和选项可能略有区别。点击图片可以查看大图。

> 已有 GLB 文件？直接点击顶部的 **打开模型…**，选中文件后跳到第 5 步。

### 1. 设置游戏目录和解包目录

点击顶部 **MHR**，展开 **MHR 目录设置**。先分清两个目录的用途。

| 输入框 | 应该选择的文件夹 | 示例 |
| --- | --- | --- |
| 游戏目录 | 游戏安装目录，打开后可看到 `re_chunk_000.pak` | `E:\SteamLibrary\steamapps\common\MonsterHunterRise` |
| 解包目录 | 存放提取结果的可写目录，工坊会在其中写入 natives\STM | `D:\MH-studio\MH\MHR` |

填好后点 **检测目录**，确认路径无误，再点 **保存目录**。路径清单使用工坊内置的 `mhrisePC.list` 即可。

![MHR 目录设置，游戏目录指向安装位置，解包目录用于保存提取结果](docs/quickstart/01-paths.png)

### 2. 选择怪物并解包

展开 **按怪物解包（MHR）**。如果列表为空，点击 **加载怪物表**。在搜索框输入 **em071**，选择 **黑蚀龙（00）**。同一编号还会列出 **混沌黑蚀龙（05）**，请按名称和变体编号区分。

第一次操作建议保留默认勾选的 **模型、材质、贴图、动作、物理**，然后点击 **解包选中怪物**。无需解包整个游戏。

![搜索 em071，选中黑蚀龙普通变体并保留五类默认资源](docs/quickstart/02-select.png)

### 3. 从解包结果进入转换

等待解包完成。工坊识别到模型后，**解包选中怪物** 旁会出现 **转换为 GLB**。点击它打开转换窗口。如果已经显示「已解包」，可直接点击转换。

> 解包目录里出现 mesh、mdf2 和贴图文件是正常的。完成下一步后才会生成可直接预览的 GLB。

![工坊已识别黑蚀龙的 mesh 路径，解包按钮旁出现转换为 GLB](docs/quickstart/03-extracted.png)

### 4. 选择动作并生成 GLB

文件名保留 **em071**，扩展名会自动补上。先点 **清空**，再勾选前两段动作。确认「已选 2 / 405 个动作」后，点击右下角 **开始转换**。实际动作总数随怪物和游戏版本而变化。

首次尝试只选几段动作可以缩短等待时间。需要完整动作时再使用 **全选**。转换期间请保持工坊打开，避免其他窗口同时写入同一文件。

![转换窗口中已选择两段动作，右下角为开始转换按钮](docs/quickstart/04-convert.png)

### 5. 预览模型与播放动作

转换完成后，工坊会载入模型。再次点击顶部 **MHR** 可收起解包面板，给预览留出更多空间。

- **播放动作**　点击左侧动作列表中的条目，用底部按钮播放、暂停、切换循环或调整速度。示例中额外的 `physics_chain` 是物理相关轨道，试播时选前两条以 em071 开头的动作。
- **调整视角**　拖动预览区旋转视角，用滚轮缩放。模型偏出画面时，点击右上角 **适应视图**。
- **找到文件**　示例输出为程序目录下的 `GLB\em071.glb`。以后可通过顶部 **打开模型…** 或模型列表重新载入，无需再次解包。

![黑蚀龙 GLB 已载入，左侧为动作列表，底部为播放控制栏](docs/quickstart/05-preview.png)

### 常用设置

- **动作名称**　选中动作后在底部输入自定义名称。模型自带动作和动作库都支持按原编号或自定义名称搜索。将鼠标悬停在动作上可查看原编号。
- **地面与网格**　在「实时参数 → 地面 / 地形」中勾选「显示地面」。地面默认关闭，网格可独立控制。地面透明度为 100% 时完全不可见。
- **版本更新**　在「程序设置」中管理启动时自动检查更新的选项。版本信息来自本仓库的 GitHub Releases。

## 从旧版本升级

关闭所有工坊窗口。备份自定义数据后，用新包的程序文件和配套资源覆盖旧版同名文件。保留自己的 GLB、解包目录、动作库和其他输出，勿清空原目录。

设置和动作名称保存在 `%APPDATA%\MH-studio\app_data` 下的 motion-studio.json 和 motion-names.json。升级时会保留有效的漫游按键。若 Alt 已用于移动，可在「程序设置」查看自动分配的精准慢速键。新版贴图缓存和音频输出分别使用 texcache 和 audio。

## 已知限制与排查

- Rise 暂不支持使用 32 位索引的模型。em071 部分动作可能出现毛发穿翼、局部片状感，某些角度可见深灰区域或白边。
- 若旧版导出的 em071 缺少毛层，请核对游戏目录和解包目录，开启附加毛层后重新转换。预览开关无法补回旧文件里没有的几何。
- Wilds 部分实体材质缺少底色贴图时会以中性灰显示。请检查模型信息栏的缺图提示，补齐资源后重新转换。
- 关闭页面不一定会取消转换。请等待任务完成后再关闭工坊，避免多个窗口同时写入同一路径。

## 从源码运行（开发者）

以下命令在源码仓库根目录运行。发行包不含源码构建所需的依赖清单。

准备 Node.js 24、npm 和 Python 3.12+。在仓库根目录用 PowerShell 运行：

```powershell
npm ci
npm run build
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\motion_studio.py
```

仅安装 requirements.txt 中的依赖时，工坊通过系统默认浏览器打开。「打开模型」默认从 `GLB/` 目录开始，转换结果默认写入同一目录。需要独立窗口时，在同一虚拟环境安装 pywebview；仅启动服务时添加 `--no-window`，在终端打开给出的完整启动地址。地址含会话凭据，请勿分享。

修改 `motion.html` 或 `src/` 后重新运行 `npm run build`。单独检查类型可执行 `npm run typecheck`。设置保存在 ``%APPDATA%\MH-studio\app_data``。

## 构建独立 EXE

请在干净的源码副本中构建，使用新输出目录。以下命令包含独立窗口依赖，参考 v0.1.2 候选构建环境（Windows x64、Python 3.13.14、Node.js 24）。构建配置会收集整个 dist 目录，冻结前请确认其中只有本次生成的页面和资源。运行时请保留 icons 中的全部变体、备用图标及映射文件，并保留 data、list 和 tools/texconv 下的配套资源。

```powershell
npm ci
npm run build
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pywebview==6.2.1 pyinstaller==6.22.3
.\.venv\Scripts\python.exe -m PyInstaller tools\mhw-studio.spec --noconfirm --distpath build\pyi-dist --workpath build\pyi-work
```

输出为 `build\pyi-dist\MH-studio.exe`。PyInstaller 只负责生成 exe；还需要把仓库中的运行资源放到 exe 同目录，组成可移植包：

```powershell
$out = 'build\pyi-dist'
Copy-Item LICENSE, README.md, THIRD_PARTY_NOTICES.md, THIRD_PARTY_LICENSES.txt -Destination $out -Force
Copy-Item data, icons, list -Destination $out -Recurse -Force
New-Item -ItemType Directory -Force "$out\docs" | Out-Null
Copy-Item docs\quickstart -Destination "$out\docs" -Recurse -Force
New-Item -ItemType Directory -Force "$out\tools" | Out-Null
Copy-Item tools\texconv -Destination "$out\tools\texconv" -Recurse -Force
New-Item -ItemType Directory -Force "$out\GLB", "$out\MH\MHW", "$out\MH\MHR", "$out\MH\MHWS" | Out-Null
```

`data`、`icons`、`list`、`tools/texconv` 等运行资源按上面的命令随包复制。游戏本体、解包产物和用户转换结果不在仓库中；使用时自备有权使用的模型、贴图和动作库。


## 许可

MH Studio 的自有代码和配套文档采用 [MIT 许可证](LICENSE)。允许使用、修改、再分发及商业使用。分发副本或实质性部分时，请保留版权声明和完整许可文本。

本授权仅覆盖项目权利人有权按 MIT 授权的内容。第三方代码、插件、工具、运行库、图标及数据遵循各自的许可条款。游戏及其资源的权利归各自权利人所有。分发包含第三方内容的程序时，还需满足相应组件的分发条件。

## 第三方说明

请一并阅读[第三方组件与资源说明](THIRD_PARTY_NOTICES.md)及[第三方许可文本](THIRD_PARTY_LICENSES.txt)。再分发前请核对实际包含的组件、授权范围和对应源码提供方式。

以下源码路径均相对于源码仓库。前端依赖版本见 `package-lock.json`，Python 运行时依赖见 `requirements.txt`。第三方组件遵循各自的许可条款。World 动作解析参考 Strackeror 的 MHW-LMT-Loader，RE 动作解析参考 AniBullet 的 fmt_RE_Motion_Rel.py；MHW chunk 解码格式与密钥表来自 JodoZT 的 MHWNoChunk（MIT）。Mod3-MHW-Importer 的来源见其目录内 README。MHW 环境生物图标来自 [CrimsonNynja/monster-hunter-DB](https://github.com/CrimsonNynja/monster-hunter-DB)（MIT；许可文件在 `icons/mhw/LICENSE-monster-hunter-DB.txt`）；`tools/re_convert/tex` 的 BC 解码器许可文件在该目录中。其余外部工具遵循各自许可。
