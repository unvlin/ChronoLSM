# Third-party baselines

- MemHub: https://github.com/shibing624/memhub, commit `993ef736ba0eb05ec00b5d87a1bdb053a412f422`. The BM25 module and Apache-2.0 license are included for parity tests; the upstream contact address was omitted from a source comment, with attribution retained and no executable-code changes.
- MIGRO: https://github.com/zOUMINGXI/MIGRO, commit `5e9580384c5156f87fa4cc5b5c4a6c8dd605d02e`. Optional LoCoMo evaluation dependency; obtain independently at the pinned revision.
- MemState: commit `945d7c45a054dfc20cdcf53e37ec2b1b31384a50` was used in the research archive. No MemState source is redistributed here.

The repository's MIT license covers project-owned files. Third-party files retain their respective upstream licenses.

```bash
git clone https://github.com/zOUMINGXI/MIGRO.git baselines/MIGRO
git -C baselines/MIGRO checkout 5e9580384c5156f87fa4cc5b5c4a6c8dd605d02e
```
