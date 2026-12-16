# 飞书批测结果可视化

前端入口为 `/#/batch-results`，也可用 `/#/batch-results?image=19` 直接定位图片。页面对比 Codex 6.1 sol / xhigh、豆包 Seed 2.1 Pro、Gemini 4 Hydrogen 的 20 张同源图片，共 60 份结果。

## 数据来源与导入

默认读取仓库下的 `feishu-test/`，可通过后端环境变量 `FEISHU_BENCHMARK_DIR` 指向其他完整批测目录。目录需保留：

- `reports/comparison.json`：逐图指标、汇总、方法说明及各产物的相对路径。
- `inputs/`：原图；三方案的逐图 `project.json`、trace/session、预览、标注 JSON 和合并导出。
- `evaluations/{model}/{NN}/`：完整自动评估会话、`report/eval_report.json` 与证据。
- 汇总中引用的逐图隔离检查证据和 `reports/per_image.csv`。

在仓库根目录执行：

```bash
backend/.venv/bin/python backend/benchmarks.py
```

脚本创建 `ws_feishu_codex`、`ws_feishu_doubao`、`ws_feishu_gemini` 三个可编辑项目，以及 `feishu_{model}_{NN}` 共 60 份评估报告，并生成 `reports/frontend_import.json` 跳转映射。图像通过现有资源库按内容去重存储。正常结束的图片标记为完成，达到轮数上限的部分结果保留为进行中。重复导入跳过已存在的项目和报告，保留用户编辑。

后端只读接口直接展示原始批测快照；标注工作台编辑的是导入副本，因此后续修改不会改变本轮对比与得分。导入和服务应使用相同的 `GROUNDING_DATABASE`、`GROUNDING_ASSETS_DIR` 和 `FEISHU_BENCHMARK_DIR`。

## 页面内容

- 汇总三方案均分、通过数量、最终目视确认数量与费用估算。
- 按学科、轮数上限和严重缺陷筛选；同图三列对比原图、交互标注和导出预览。
- 搜索指代表达，点击表达或图元查看对应区域；支持减去区域与透明度调整。
- 结果详情展示六维质量分、缺陷、隔离证据、图像描述和逐轮工具参数/返回值，包括检验、修复和终止记录。
- 跳转到对应项目的当前图片或独立自动评估报告，下载标注 JSON、完整 trace 和逐图 CSV。

均分来自严格无 GT 评估。自主 Agent 的 `render_and_verify`、修复次数和最终目视确认分别展示；独立 verifier 的启用情况也单独说明。Codex 会话没有精确 token 费用，显示“不可获取”；外部模型费用按运行时定价估算。具体口径以页面“评分与运行口径”和原始报告为准。

## 接口

| 接口 | 用途 |
| --- | --- |
| `GET /api/benchmarks/feishu` | 汇总、60 条结果与编辑/评估跳转 ID |
| `GET /api/benchmarks/feishu/results/{model}/{index}` | 单方案单图的标注、统一执行轨迹、usage 和评估原文 |
| `GET /api/benchmarks/feishu/files/{relative}` | 仅提供汇总引用的图片、标注、报告、轨迹和导出包 |

文件服务限制在数据根目录，并使用精确文件清单；不会将整个本地目录挂载为静态资源。详情接口按需加载，不重复传输内嵌原图。

## 验证

```bash
npm run build
backend/.venv/bin/python -m unittest discover -s backend -p test_benchmarks.py -v
```

集成测试覆盖原始结果只读、文件访问边界、图像资源落盘、终止状态映射以及重复导入保留编辑。
