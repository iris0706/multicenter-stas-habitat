# 研究代码公开包 v2（软件版本 0.1.1）

仓库：https://github.com/iris0706/multicenter-stas-habitat 。沿用 MIT 许可证，见 `LICENSE`。英文使用说明见 `README.md`。本版是部分研究代码公开包，不是论文四方法完整复现包。

## 包含什么

1. 归档的 CT 与肿瘤 mask 预处理流程。
2. H1–H4 固定通道及 CT、mask、生境图同步空间增强。
3. 单通道和五通道三维 DenseNet-121 网络结构，不含训练权重。
4. 四方法预测评价：AUC、bootstrap 置信区间、AUPRC、Brier、校准、DCA、配对 DeLong 和 Holm 校正。
5. 新增的冻结质心分配接口，以及只使用虚构数据的测试和示例。

## 目前不能声称完整复现

在本次检查的项目归档中，尚未找到完整原始生境体素特征生成、字典拟合，以及影像组学特征提取、筛选、插补和 SVM/RF 拟合流程。因此这不是从原始 CT 开始复现论文全部四方法的完整代码包。新增的质心接口只接受既有特征图和训练集冻结参数，不能替代缺少的原始源码。

没有打包患者影像、mask、临床资料、患者编号、预测、模型权重、生境质心、拟合对象或本机绝对路径。内部来源映射单独保留，不在压缩包内。请勿将真实输入数据拷入公开目录。

## 如何试用

在独立 Python 3.12 环境中，从本包根目录执行：

```bash
python -m pip install -r requirements-evaluation.txt
python -m unittest discover -s tests -v
python examples/make_synthetic_predictions.py --output synthetic_predictions.csv
python -m stas_habitat.evaluate --predictions synthetic_predictions.csv --cohort external_test --output-dir synthetic_results
```

示例数据完全虚构，不用于论文。输出目录必须是新的；评价接口不选择测试集阈值。需要报告敏感度等指标时，用 `--thresholds` 提供已经锁定的验证集阈值 JSON。影像部分另需安装 `requirements-imaging.txt`。

实际完成和未完成的验证见 `VALIDATION.md`，不能把跳过的影像测试理解为已经通过。依赖列表不是原始训练环境锁定文件。缺少的原始源码仍待补齐；引用此代码时请记录具体提交标识。患者数据、模型权重和拟合对象不随代码公开。
