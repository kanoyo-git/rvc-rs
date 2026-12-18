# Бенчмарки

## Разделение аудио (PyMSS)

`pymss_compare.py` измеряет один трек с оригинальным Python PyMSS CLI и нативным `nvc pymss` на одинаковых весах и настройках. После каждого прогона `ffprobe` сверяет имена файлов, частоту дискретизации, каналы, кодек и длительность WAV.

```bash
taskset -c 4,5 python3 bench/pymss_compare.py \
  --baseline /path/to/pymss-baseline --python /path/to/pymss-baseline/.venv/bin/python \
  --rust-binary target/release/nvc --rust-lib-dir /path/to/libtorch/lib \
  --model-dir /path/to/model-dir --model HTDemucs4.th --input stereo.wav \
  --threads 2 --runs 3 --json /tmp/nvc-pymss-benchmark.json
```

Для CUDA укажите CUDA-сборки Python и Rust и добавьте `--device cuda --gpu 0 --gpu-stats`. `--param KEY=VALUE` передаёт обеим версиям одну настройку инференса (флаг можно повторять). VRAM опрашивается по PID каждые 200 мс.

## NVC v2, FCPE и RMCPE

- [RMCPE.md](RMCPE.md) — гибридный метод извлечения F0 (RMVPE + FCPE) с проверкой периода по сигналу
- [FCPE.md](FCPE.md) — проверка и замеры нативного инференса FCPE
- `bench/nvc2/` — оценка качества и профилирования NVC v2
