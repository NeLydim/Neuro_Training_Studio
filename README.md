# Neuro Training Studio

Автономное неофициальное Windows desktop-приложение для подготовки записей и датасета, Qwen3-8B QLoRA, сравнения моделей и подготовки экспорта к Neuro At Home.

## Реализованы этапы 1–9

- **Записи:** импорт локальных аудио/видео и одиночных публичных YouTube-ссылок через yt-dlp, SHA-256, подтверждение размера и удаления.
- **Обработка:** настоящий FFmpeg, WhisperX worker, diarization, последовательная очередь, отмена и retry.
- **Датасет:** ручная правка текста и говорящих, verified-only assistant, context → response, split по стримам, general и Neuro protocol JSONL.
- **Обучение:** реальный Unsloth/TRL worker, pilot-лимит, параметры QLoRA, checkpoints, resume и cooperative stop.
- **Сравнение:** последовательный запуск двух GGUF через llama.cpp, сохранение ответов и protocol suite без выполнения действий.
- **Экспорт:** LoRA manifest, merge/GGUF worker, hashes и базовая inference-проверка.
- **Голос:** необязательный изолированный F5-TTS zero-shot с подтверждением прав.

Приложение не требует Neuro At Home для запуска, не меняет его production-настройки и не исполняет действия модели.

## Запуск в Windows

Требуется Python 3.11 с Tkinter. Для самого интерфейса внешние Python-пакеты не нужны.

Дважды щёлкните:

```text
NeuroTrainingStudio.cmd
```

Или из папки проекта:

```bat
py -3.11 -m neuro_trainer
```

При первом запуске создаётся `workspace` рядом с кодом. Её можно сменить кнопкой «Выбрать workspace…». Записи, модели, датасеты, checkpoints и журналы не попадают в Git.

WhisperX, Unsloth, yt-dlp и F5-TTS устанавливаются только в **отдельные окружения**. Приложение не скачивает их молча: перед большими загрузками показывается подтверждение. Для YouTube сначала показываются название, длительность и оценка размера; cookies и плейлисты не используются.

## Проверка в облаке

```bash
xvfb-run -a python3 -m unittest discover -s tests -v
```

Текущий результат: **53 теста, 53 прошли**.

Проверены настоящие Tk-окна, прокрутка, настоящий FFmpeg на синтетическом видео, дочерние процессы, сохранение состояния, dataset export, настоящие HTTP health/chat/process controls и полный сквозной workflow. WhisperX, Unsloth, GGUF conversion и F5 в облаке проверены через явные test doubles — **реальные ML-модели в облаке не запускались**.

## Документы

- `docs/USER_GUIDE.md` — использование приложения по шагам;
- `docs/PC_HANDOFF.md` — задание для PC-итерации Kimi: установка окружений и проверка на вашем RTX 5070 Ti;
- `docs/STATUS.md` — точный статус реализации и тестов;
- `docs/AUDIT.md` — архитектура Neuro At Home и фактический CALL-контракт;
- `docs/PLAN.md` — архитектура приложения и этапы;
- `docs/NEURO_COMPATIBILITY.md` — обязательные проверки перед подключением модели.

## Важные ограничения

- Qwen3-8B текстовая: старый mmproj от Qwen3.8 с ней несовместим. Vision в тестовом профиле Neuro придётся явно отключить; полная совместимость не обещается автоматически.
- Reasoning нельзя отключать. Training worker не использует `enable_thinking=false`.
- `basic_inference_passed` означает только успешный запуск и ответ. ACT/DELAY/CALL и web tool loop нужно отдельно проверить в Neuro At Home.
- Голос F5-TTS и его pretrained-веса имеют отдельные лицензионные ограничения; права на записи и голос проверяются отдельно.
