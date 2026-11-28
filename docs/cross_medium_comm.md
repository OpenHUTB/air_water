# 跨介质通信（空–水）

本仓库面向空海一体数据集。**水域与空域通信**是跨介质协同的关键能力；实验平台仍为 **HoloOcean**。

## 背景

- 高速跨介质航行器的传感与多源融合：  
  Duan et al., *Marine Sensing Systems for High-Speed Trans-Media Vehicles*, Journal of Sensors, 2026.  
  https://doi.org/10.1155/js/7435046  
  （综述传感器演进与多源融合，说明跨介质场景下通信/传感需一并考虑。）
- 多介质平台结构示例（水陆空三栖）：  
  专利 CN113459739B《一种水陆空多功能三栖无人机》  
  https://patents.google.com/patent/CN113459739B/zh  
  （可飞、可水面漂浮/推进、可陆地行驶的载具构型，对应多层平台背景。）

## 链路分类（数据与模型）

| 链路 | 典型介质 | 当前仿真 | 数据字段 |
|------|----------|----------|----------|
| AUV → USV / UAV（水声） | 水 | HoloOcean `AcousticBeaconSensor` | `acoustic_beacon/data.csv`：`link`、`medium=water` |
| UAV ↔ USV（空–水界面） | 空气 / 近水面 | 规划中（光 modem 或受限信道） | 预留 `link=air_surface`、`medium=air` |
| 经水面中继 | 水声 + 空地 | 后续 | 中继事件表 |

`link` 取值约定：

- `auv_sv`：水下 → 水面  
- `auv_uav`：水下 → 空中（经水体/界面近似，当前为水声 beacon）  
- `uav_sv` / `sv_uav`：空–水界面  
- `relay_*`：中继转发（后续）

## 与采集脚本的关系

- 已实现：`examples/collect_3layer_acoustic.py`（三层位姿 + AUV 双锚点水声 ping，含 `link`/`medium` 列）  
- 已实现：`examples/collect_acoustic_minimal.py`（AUV→UAV）  
- 规划：空–水光/射频简化链路示例（仍用 HoloOcean）

## 参考列表（写论文/README 时可引用）

1. Duan H, Mo Y, Hu Y, et al. Marine Sensing Systems for High-Speed Trans-Media Vehicles: A Bibliometric Analysis of Sensor Evolution and Multisource Fusion Frontiers. Journal of Sensors, 2026. doi:10.1155/js/7435046  
2. 张丹, 夏志豪, 马威战, 等. 一种水陆空多功能三栖无人机: CN113459739B. 2022-06-14.  
3. HoloOcean 文档与本仓库 `examples/` 采集示例
