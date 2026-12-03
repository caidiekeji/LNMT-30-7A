# 预筛语料放置处

`zh-de.tsv` / `zh-ru.tsv`（每行 `中文<TAB>目标语`，约 500 MB 合计）体积太大，
不随源码包分发。获取方式二选一：

1. 在国际带宽机器上跑 `python scripts/harvest_opus.py --out data/ship`；
2. 直接 `python scripts/prep.py --out data/v3`，它会走 hf-mirror 拉 zh-en/ko/ja/vi，
   zh-de / zh-ru 若本机没有预筛包则回退 OPUS 直连（慢）。

`tests/test_preflight.py` 需要 `zh-de.tsv` 作夹具；缺文件时它会明确 SKIP。
