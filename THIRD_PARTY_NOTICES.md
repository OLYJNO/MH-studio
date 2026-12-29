# MH Studio 第三方组件与资源说明

MH Studio 自有代码及配套文档的授权见 [LICENSE](LICENSE)。下列组件、素材和数据保留各自的版权与许可。项目的 MIT 许可仅适用于权利人有权按该方式授权的内容。本文用于标明来源，不能代替第三方许可或证明已取得全部再分发权。

[第三方许可与版权文本](THIRD_PARTY_LICENSES.txt) 按组件及来源文件分节，可搜索组件名称。文件包含构建工具和传递依赖的声明。使用不同环境自行构建时，请按实际版本和附带文件复核。

## 界面及运行环境

| 组件 | 用途与来源 |
|---|---|
| [Three.js](https://github.com/mrdoob/three.js) 0.186.1 | 前端 3D 预览，MIT |
| [CPython](https://www.python.org/)、[PyInstaller](https://pyinstaller.org/) | Python 运行环境与程序构建。保留 Python 及附带库的声明、PyInstaller 的许可与例外条文 |
| [NumPy](https://numpy.org/)、[Pillow](https://python-pillow.org/)、[python-zstandard](https://github.com/indygreg/python-zstandard) | 数值、图片及压缩数据处理，附带库另有声明 |
| [pywebview](https://github.com/r0x0r/pywebview)、[pythonnet](https://github.com/pythonnet/pythonnet)、[clr_loader](https://github.com/pythonnet/clr-loader) | 原生窗口及 .NET 桥接 |
| [proxy_tools](https://github.com/jtushman/proxy_tools/blob/db43f1e35d4f90a65c5a4d56d9e9af88212ec6e6/LICENSE.txt)、Bottle、cffi、cryptography、MarkupSafe、packaging、pycparser、typing_extensions、setuptools 等 | 运行及构建依赖。proxy_tools 的源码和上游许可文件注明 BSD，随附其原文 |
| Microsoft Visual C++、.NET、[WebView2](https://developer.microsoft.com/microsoft-edge/webview2/) | 系统运行环境与随附组件分别适用 Microsoft 条款。WebView2 的加载器与完整浏览器运行时是不同组件 |

## 模型与贴图处理

- [Mod3-MHW-Importer](https://github.com/AsteriskAmpersand/Mod3-MHW-Importer/tree/364c2609562436cbbee8dca3a2c91c1a4fe6bc6c) 来自 AsteriskAmpersand。工坊使用含本地权重读取修订的版本。其 common/crc.py 标有 Martin Scharrer 的 GPL-3.0-or-later 声明，boundingbox/msbr.py 另有 David Butterworth 的版权及许可。插件内的 TexConv.exe 和 MHWorldTex.exe 按原有来源分别处理，后者由上游致谢 Jodo 提供定制转换器。
- [Feuleur 的 blender-mhworld-tools-suite](https://github.com/Feuleur/blender-mhworld-tools-suite/tree/46400566eb263b81402ea625912adab12df7097a) 提供 DXGI 解码器及材质属性、贴图字典，保留 MIT 许可。
- 外置 tools/texconv/texconv.exe 对应 [Microsoft DirectXTex may2026](https://github.com/microsoft/DirectXTex/releases/tag/may2026)，保留该版本 MIT 许可。此版本说明仅针对外置文件。
- [AsteriskAmpersand 的 MHWs Tex Chopper 1.0.0](https://github.com/AsteriskAmpersand/MHWs_Tex_Chopper/releases/tag/1.0.0) 用于 Wilds 贴图转换。上游声明 GPLv3，[标签源码](https://github.com/AsteriskAmpersand/MHWs_Tex_Chopper/tree/1.0.0) 供追溯。标签文件与该工具内嵌的部分构建材料存在差异。
- oo2core_8_win64.dll 是 [Oodle](https://www.radgametools.com/oodle.htm) 组件，用于 World 归档读取。其使用和分发取决于适用的第三方条款。
- World 动作解析参考 Strackeror 的 MHW-LMT-Loader，RE 动作解析参考 AniBullet 的 fmt_RE_Motion_Rel.py。World 归档格式相关参考包括 JodoZT 的 MHWNoChunk。

## 图标和数据

- 怪物猎人系列名称、游戏画面及相关素材的权利归 CAPCOM 等相应权利人所有。MH Studio 是独立工具。界面中的图标和数据不随自有代码一并按 MIT 授权。
- World 与 Rise 的部分图标来自对应游戏 UI。Wilds 的变体及备用图标来自《怪物和环境生物 1.040》参考表。World 环境生物图标参考 [CrimsonNynja/monster-hunter-DB](https://github.com/CrimsonNynja/monster-hunter-DB/tree/566883a729757a83b596b6ba9963132a9d19afca)，保留[数据库许可](icons/mhw/LICENSE-monster-hunter-DB.txt)和[变体映射](icons/mhw/endemic-life-icons.json)。通用环境生物占位图由本地脚本生成。
- 名称和物种数据参考游戏资料、冰块和 Jodo 的 World 数据表、SunBreak 怪物 ID 表以及 Wilds 参考表。资源路径清单保留原文件与原署名，Rise 清单的贡献者见 list/mhrisePC.list 首行。

