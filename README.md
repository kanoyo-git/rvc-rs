# NVC Studio

Нативная реализация **NVC v2 / v3** (конвертация голоса, послойные каверы, дообучение без дискриминатора) и **PyMSS** (разделение аудио на дорожки) на Rust и LibTorch, без Python в рантайме.

[Открыть в Colab](https://colab.research.google.com/github/kanoyo-git/rvc-rs/blob/main/NVC-Studio.ru.ipynb) · [English notebook](https://colab.research.google.com/github/kanoyo-git/rvc-rs/blob/main/NVC-Studio.ipynb) · [Релизы](https://github.com/kanoyo-git/rvc-rs/releases)

## Возможности

- **NVC Studio (`nvc serve`)**: веб-интерфейс на Rust/WebAssembly (Leptos CSR) поверх Axum с вкладками конвертации, каверов, разделения дорожек, дообучения NVC v2, библиотеки и справки.
- **Конвертация голоса (`nvc infer`)**: перенос вокала и речи моделями NVC v2 (flow-matching CFM + NSF-HiFiGAN 44.1 кГц) со встроенным индексом тембра (`--index-rate`), выбором солвера ODE (`midpoint`, `euler`, `heun`) и шагов (по умолчанию 12, `--nvc2-steps`), pretrain CFG (`--nvc2-cfg`) и автоподстройкой регистра (`--auto-register`).
- **Каверы (`nvc cover`)**: послойное разделение песни через PyMSS на минус, основной голос, бэки и реверб, независимая конвертация сухих дорожек через NVC v2 и обратное сведение. Включает кеширование промежуточных дорожек в `TEMP/cover-cache` (отключается флагом `--use-cache false`).
- **Разделение аудио (`nvc separate`, `nvc pymss`)**: пресеты BS-RoFormer и Mel-Band-RoFormer (вокал/инструментал, основной голос/бэки, снятие реверба) и прямой доступ к каталогу PyMSS.
- **Дообучение NVC v2 / v3 (`nvc train` / `nvc finetune-nvc2`)**: дообучение одного диктора от базового претрейна **NVC V3** (`nvc_v3.pt`, `mHuBERT-147@L9 + TimbrePerceiver + bn=96`, по умолчанию), **NVC V2.5** (`nvc_v2_5.pt`) или **NVC V2** (`nvc_v2.pt`) без дискриминатора, укладывается в 8 ГБ VRAM. Поддерживает автоподбор шагов (`--auto-steps`), регуляризацию L2-SP (`--l2sp-weight`), аугментации высоты/деградации и дистилляцию null-CFG (`--null-cfg-prob`), а также встраивает индекс диктора прямо в итоговый чекпойнт.
- **Импорт по ссылке и загрузка весов по требованию**: загрузка голосов и претрейнов NVC из `.pt`/`.pth`/`.zip` и публичных ссылок (Google Диск, MEGA, Яндекс Диск, MediaFire, Hugging Face). Базовые претрейны (**NVC V3**, **NVC V2.5**, **NVC V2**), вокодер PC-NSF-HiFiGAN 44.1 кГц, mHuBERT-147, ContentVec, RMVPE, FCPE и веса PyMSS скачиваются автоматически с проверкой SHA-256 при первом запуске задачи.

## Сборка

Нужны Rust, компилятор C++, CMake, FFmpeg и `curl`, а также [LibTorch](https://pytorch.org/get-started/locally/) (CPU или CUDA). На Windows добавьте `%LIBTORCH%\lib` и FFmpeg в `PATH`; `go-webui.bat` запускает Studio.

```bash
export LIBTORCH=/path/to/libtorch
export LD_LIBRARY_PATH="$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./scripts/build-studio.sh
cargo build --release --locked -p nvc
```

Для пересборки фронтенда WebAssembly (`./scripts/build-studio.sh`) требуются таргет `wasm32-unknown-unknown` и `wasm-bindgen-cli`. Для ускорения PyMSS через ONNX Runtime / DirectML доступна опциональная фича `--features onnx`.

## Запуск

```bash
nvc serve --open
nvc infer --model assets/weights/voice.pt --input song.wav --output out/
nvc cover --model assets/weights/voice.pt --input song.flac --output covers/
nvc separate --input song.flac --output stems/ --preset vocals-bs-roformer-368
nvc pymss list
nvc model-info assets/weights/voice.pt
```

Дообучение NVC v3 (`nvc_v3.pt`, `nvc_v2_5.pt` и `nvc_v2.pt` при отсутствии скачиваются автоматически):

```bash
nvc train \
  --pretrain assets/pretrained_nvc2/nvc_v3.pt \
  --input datasets/artist/ \
  --name artist_nvc3 \
  --auto-steps
```

Извлечение высоты тона (`--f0-method`) поддерживает `rmvpe` (по умолчанию), `fcpe` и гибридный режим `rmcpe` ([устройство и измерения RMCPE](bench/RMCPE.md), [проверка FCPE](bench/FCPE.md)).

Справку по всем параметрам выводит `nvc <команда> --help`. Для доступа по сети: `nvc serve --listen 0.0.0.0`, через публичный туннель: `nvc serve --public-url <https-адрес>` или `nvc serve --colab`.

## Каталоги весов

Голосовые модели NVC v2 хранятся в `assets/weights/` (`.pt` / `.pth`), базовые претрейны NVC v2 для дообучения — в `assets/pretrained_nvc2/`. Остальные веса Studio и CLI скачивают сами при первом использовании:

| Компонент | Назначение |
| --- | --- |
| `assets/weights/*.pt` | Голосовые модели NVC v2 / v3 (со встроенным индексом) |
| `assets/pretrained_nvc2/nvc_v3.pt` | Базовый претрейн **NVC V3** (`mHuBERT-147 + TimbrePerceiver`, 444 ч, по умолчанию) |
| `assets/pretrained_nvc2/nvc_v2_5.pt` | Базовый претрейн **NVC V2.5** (440 ч) |
| `assets/pretrained_nvc2/nvc_v2.pt` | Базовый претрейн **NVC V2** (440 ч) |
| `assets/vocoders/pc_nsf_hifigan_2025/` | Вокодер PC-NSF-HiFiGAN 44.1 кГц (автозагрузка; совместим с `nsf_hifigan_2024`) |
| mHuBERT-147 / ContentVec (`assets/mhubert147/`, `assets/contentvec/`) | Извлечение содержания при инференсе и дообучении |
| RMVPE, FCPE (`assets/rmvpe/`, `assets/fcpe/`) | Извлечение F0 (`rmvpe`, `fcpe`, `rmcpe`) |
| `assets/pymss_weights/` | Модели разделения PyMSS (`separate`, `pymss`, `cover`) |

## Google Colab

Блокноты [NVC-Studio.ru.ipynb](NVC-Studio.ru.ipynb) и [NVC-Studio.ipynb](NVC-Studio.ipynb) скачивают сборку `0.4.0` под PyTorch в среде Colab, в ячейке `1` заранее загружают выбранные претрейны (`NVC V3` по умолчанию, `NVC V3 + V2.5`, `NVC V2 + V2.5 + V3`), вокодер PC-NSF-HiFiGAN 44.1 кГц, mHuBERT-147, RMVPE, FCPE и модели BS-RoFormer для каверов (отключается в ячейке `0`), после чего запускают Studio. Вход защищён логином `nvc` и паролем (`NVC_SHARE_PASSWORD`), а раздел «Без интерфейса» дублирует конвертацию, каверы, разделение и дообучение через CLI-ячейки.

## Бенчмарки и лицензия

Инструкция по замерам разделения аудио и отчёты по FCPE/RMCPE: [bench/README.md](bench/README.md).

Проект распространяется под лицензией [MIT](LICENSE). Сторонние компоненты и их лицензии перечислены в [THIRD_PARTY.md](THIRD_PARTY.md).
