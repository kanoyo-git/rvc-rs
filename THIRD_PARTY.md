# Сторонние компоненты

## NVC Studio

Интерфейс Studio собран на [Leptos](https://leptos.dev) (MIT) в WebAssembly; переводы RU/EN и архитектура NVC v2 основаны на проекте NVC, подключённом к нативному движку на Rust. [NVC](https://github.com/kanoyo-git/NVC) · [Лицензия MIT](LICENSE)

Шрифты интерфейса: IBM Plex Sans и IBM Plex Mono ([SIL Open Font License 1.1](https://github.com/IBM/plex/blob/master/LICENSE.txt)).

## PyMSS и PyMSS Core

Каталог моделей разделения вокала и профили BS-RoFormer / Mel-Band-RoFormer / HTDemucs основаны на компонентах KitsuneX07. [Лицензия PyMSS](licenses/pymss.txt) · [Лицензия PyMSS Core](licenses/pymss-core.txt)

## Энкодеры, вокодер и методы F0

При инференсе и дообучении NVC v2 используются модели ContentVec ([contentvec](https://github.com/auspicious3000/contentvec), MIT), RMVPE, FCPE (`torchfcpe`) и DiffSinger Community NSF-HiFiGAN 44.1 кГц ([OpenVPI Vocoders](https://openvpi.github.io/vocoders/), CC BY-NC-SA 4.0) / PC-NSF-HiFiGAN. Недостающие веса загружаются при первом использовании с проверкой контрольных сумм.

## Загрузка по ссылке

Для HTTP-загрузок и разбора публичных ссылок Studio использует `reqwest`, `percent-encoding` и `scraper`. Файлы MEGA расшифровываются с помощью `mega-rs`. [Лицензии компонентов](licenses/shared-links.txt)
