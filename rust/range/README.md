# golf-range: 3D 弹道模拟练习场

输入测球仪常见的数据（球速、发射角、水平方向、转速、旋转轴），看这一杆在真实尺寸的练习场里怎么飞、怎么弹、怎么滚。

物理全部来自 [`rust/trajectory`](../trajectory)，画面不改动任何数字。画面用 Bevy（Rust 3D 引擎），不需要安装 Unreal 或 Blender。

## 运行

```powershell
cargo run --release                                   # 打开练习场
cargo run --release -- ../trajectory/example_input/pga_bag.json   # 带一组击球，按 N 打下一杆
cargo run --release -- --watch live.json              # 文件一更新就自动打出最后一杆
```

第一次编译要几分钟。在 Windows 上如果报 `LNK1104 cannot open file`，是文件夹路径太长，先设一个短的编译目录：

```powershell
$env:CARGO_TARGET_DIR = "C:\gcbuild"
```

## 操作

| 按键 | 作用 |
|---|---|
| 空格 | 击球 |
| N | 打文件里的下一杆 |
| R / P | 重放 / 暂停 |
| 1–6 | 镜头：发球区、跟球、侧面、落点、球特写、自由 |
| Tab | 隐藏面板 |

自由镜头：按住鼠标左键转向，W A S D 移动，E / Q 升降，Shift 加速。
想看清球怎么转，用"球特写"并把速度调到 0.01x 左右。面板可切换中英文。

## 击球文件

JSON，字段和 `golf-traj` 相同，可以是一杆、一个列表，或 `{"shots": [...]}`：

```json
{"label": "7 iron", "units": "imperial", "ball_speed": 120, "vla": 16.3, "hla": -1, "total_spin": 7097, "spin_axis": 4, "wind_speed": 8, "wind_from_deg": 90}
```

也接受 `golf-traj batch` 的 CSV，列依次是：球速 mph、发射角、水平方向、转速、旋转轴、风速 mph、风向、气压 psi、气温 °F、湿度 %。后五列可以不填。

测球仪软件每打一杆就覆盖写一次 `live.json`，配合 `--watch` 就能实时显示。

## 截图

```powershell
cargo run --release -- --capture shot.png --view follow --at 3 --shot 1 --size 1920x1080 --no-ui
```

## 哪些是真实的，哪些不是

- **飞行：** 空气密度（海拔、气温、湿度）、随高度变化的风、阻力、升力、转速衰减都算。误差和与 FlightScope 的差距见 [`rust/trajectory`](../trajectory)。
- **弹跳和滚动：** 先按落点判断是果岭、球道、浅长草还是沙坑，再用对应的地面参数算。误差比飞行大，所以结果里给的是总距离范围。
- **落点之后不再换地面：** 球从球道滚上果岭或滚进沙坑时，仍按落点的地面计算。
- **场地是平的：** 沙坑的凹陷、果岭的坡度只是画面，不影响球。球也不会撞到旗杆、树和距离牌。
- **偏离中线超过 72 m 或超过 335 m：** 那里画面上有土坡，但物理仍按平地算，球可能会钻进坡里。
- **球飞远后会放大显示**，否则看不见。面板上可以关掉。球和场地其他部分都是真实尺寸。
- 没有球员、球杆和声音。

`assets/FiraMono-subset.ttf` 是 Fira Mono 字体（SIL Open Font License 1.1），用来画距离牌。
