# GCFive UE5 练习场

UE 5.9 C++ 项目。球的飞行由 GCFive 的 Rust 弹道库计算（`Native/` 编译成 DLL）。

- 需要：Windows、UE 5.9、带 C++ 工具的 Visual Studio 2022、[Rust](https://rustup.rs)。
- 第一次：先运行 `BuildNative.ps1`（编译弹道 DLL，不随仓库提供），再双击 `GCFive.uproject`，提示编译模块时选 Yes。
  路径要短，例如放在 `D:\GCFive`，太长时 UE 会编译失败。
- 打开：双击 `GCFive.uproject`，点 Play，再点一下画面。
- 界面是英文，样式参考 TrackMan：左侧最多 8 块自选数据（Edit tiles），右侧是本次的击球记录，点一条可以重看；
  左下角的球杆圆标打开 SHOT SETUP；右上角是 CLOSEST TO PIN、ALL DATA、SHOT SETUP。
  同一球杆打两杆以上，ALL DATA 里会显示平均值和标准差。自选的数据会保存。
- 字体：标题和数字用 Oswald SemiBold（来自 Fontsource），其余用 Lato（来自 Google Fonts），放在 `Content/Fonts/`，都是 SIL Open Font License，全文在同一文件夹的 `OFL.txt`。缺文件时改用引擎自带的 Roboto。
- 按键：1–6 发球区 / 跟球 / 侧面 / 落点 / 球特写 / 自由；空格重播，P 暂停，回车击球；
  G 打旗，T 选择数据，Tab 全部数据，E 击球设置，H 隐藏界面；F1–F7 直接打预设球杆。
- 每杆有 30 项计算结果，另有 3 项球杆估算（杆面角、挥杆路径、杆面对路径）。估算只由球的数据反推，
  攻角用典型值，并假设打在甜蜜点，不是实测。没有杆头速度、击球效率和攻角。
- 黄字表示飞行超出弹道模型的实测范围，结果是外推的。
- 打旗：选果岭（50 到 300 码）和旗位（前、中、后），瞄准线自动对准旗杆，打完显示离旗多远，并统计最近和平均。
  距离按瞄准线计算。慢速滚过洞口的球算进洞；球不会撞到旗杆。
- 果岭速度按 Stimpmeter 的英尺和英寸设置（5 ft 0 in 到 15 ft 11 in），只对落在果岭上的球起作用，决定滚多远。
  果岭硬度单独设置，决定弹跳。两者没有可靠的换算关系。
- 弹道库按固定的 GCFive 提交引用（`Native/Cargo.toml`）。改了 `rust/trajectory` 后，要更新那里的 `rev` 才会用上。
- 布局与 `rust/range` 相同。落点决定用果岭、球道、浅长草还是沙坑来算弹跳和滚动。
- 物理按平地计算。沙坑凹陷和果岭隆起只是画面效果，球的高度跟着画面调整。
- 树来自 UE5 自带的 Procedural Vegetation Editor 插件。
- 草的扫描模型和贴图来自 [Poly Haven](https://polyhaven.com)：`grass_bermuda_01`、`grass_medium_01`；沙坑是 `dense_sand`，林地是 `forest_floor`（调暗并去掉秋叶的鲜艳颜色）。都是 CC0 授权，可商用。

## 重新生成

- Rust 库：关掉 UE5，运行 `BuildNative.ps1`，再编译项目。
- 草、球、旗子和材质：
  1. 从 Poly Haven 下载 `grass_bermuda_01` 和 `grass_medium_01`（4K FBX 和贴图），导入 UE5，再把网格导出成 OBJ。
  2. 把 `grass_medium_01_alpha_4k.png` 转成 8 位，存为同一文件夹的 `alpha_8bit.png`。
  3. 下载 `dense_sand` 和 `forest_floor` 的 4K JPG，各存成 `<素材名>/Diffuse.jpg`、`nor_dx.jpg`、`Rough.jpg`。
  4. `python Tools/make_meshes.py <输出>`
  5. `python Tools/make_scan_turf.py <Poly Haven 文件夹> <导出的 OBJ 文件夹> <输出>`（需要 Pillow）
  6. `UnrealEditor-Cmd GCFive.uproject -run=pythonscript -script="<项目>/Tools/build_assets.py <输出> <Poly Haven 文件夹>"`
- 截图：`UnrealEditor GCFive.uproject -game -GolfShots=tee@0,side@9 -GolfFolder=<文件夹> -GolfClub=6`（预设编号从 0 开始；`-GolfTable`、`-GolfForm` 打开面板，`-GolfNoPanel` 不显示界面）。
  `click:x:y@0` 和 `key:Tab@0` 模拟点击（1600×900 坐标）和按键，结果写进日志。
  任意位置用 `free:前方米数:右侧米数:高度:俯仰:朝向@0`。
- 测试：自动化测试 `GCFive`。对照数据来自命令行程序 `golf-traj`，输入是 `Tests/reference_input.json`。
