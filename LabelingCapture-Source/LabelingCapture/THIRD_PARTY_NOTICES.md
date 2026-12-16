# 许可与第三方说明

自 2026.12.14.3 起，LabelingCapture 采用 GNU Affero General Public License 第 3 版（SPDX 标识 `AGPL-3.0-only`）。许可全文见 [LICENSE](LICENSE)。本程序按许可条款提供，不附带担保。以往依据 Apache-2.0 发布的自研代码仍保留当时的授权，历史文本见 [Apache-2.0.txt](third_party_licenses/Apache-2.0.txt)。本次变更不重新授权第三方软件、权重或外部素材。

## 本版源码

安装版和便携版的 `Source/` 目录包含本版应用源码、构建脚本、示例配置、测试、图片和默认权重。构建方法见 [README.md](README.md)。在安装目录中，请从 `Source/` 打开本文以使用相对链接。[GPL 第 3 版](third_party_licenses/GPL-3.0.txt) 和 LGPL 等许可文件位于 `Source/third_party_licenses/`。随包保留的组件元数据位于 `_internal/`。

## 主要组件和权重

- Ultralytics 8.4.208、ultralytics-thop 2.2.5 和 ultralytics-platform 0.1.108 使用上游 AGPL 第 3 版条款。随包的 `Source/third_party_sources/` 收录构建时安装的这些 Python 包的源码与上游许可。另见 [Ultralytics 许可说明](https://www.ultralytics.com/license)、[许可原文](third_party_licenses/Ultralytics-LICENSE)和 [8.4.208 项目页](https://pypi.org/project/ultralytics/8.4.208/)。
- `models/` 下的 YOLO11n 检测、姿态和分割权重按 Ultralytics 的 AGPL-3.0 方案分发。模型来自 [Ultralytics Assets](https://github.com/ultralytics/assets)。用户另行下载或导入的模型应分别核对其来源和许可。
- 本版通过动态库调用 Qt、PySide6 Essentials 和 Shiboken 6.12.0，使用适用的 [LGPL 第 3 版](third_party_licenses/LGPL-3.0.txt) 条款。可按许可修改和替换这些库，并为调试所做修改而进行逆向工程。请保留相关声明。参见 [Qt 开源许可说明](https://www.qt.io/development/open-source-lgpl-obligations)、[Qt 源码归档](https://download.qt.io/archive/qt/6.12/6.12.0/single/)及 [Qt for Python 源码](https://code.qt.io/cgit/pyside/pyside-setup.git/)。pynput 1.8.2 为 LGPLv3，随包提供其 Python 源码。
- PyTorch、Torchvision、OpenCV、NumPy、ONNX、MSS 及其他依赖沿用各自条款。详见各组件的许可、版权声明及随附的第三方声明。构建环境版本清单见 `Source/third_party_sources/versions.txt`。

## 界面素材

- `picture/guider.jpg` 为项目提供的角色素材，图标文件位于 `picture/`。原有图片和图标的权利归原权利人所有。再发布前请确认有相应使用和分发权限。
- `picture/guide/` 的操作示例由 `tests/render_guide.py` 从应用界面生成，场地为程序绘制的示例，未使用用户数据集、摄像机画面或模型预测结果。
- 引导的叙述形式参考了 Repo2Gal。应用未使用该项目的源码。
