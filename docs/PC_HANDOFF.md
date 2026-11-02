# Задание для PC-итерации Kimi: реальная проверка Neuro Training Studio

Дата: 2026-11-02  
Репозиторий: `NeLydim/Neuro_Training_Studio` (приватный)  
Рабочая папка: отдельная, например `C:\Ai\NeuroTrainingStudio`  
Целевая машина: Windows 11, RTX 5070 Ti 16 ГБ

## 0. Границы работы

1. Сначала прочитай `README.md`, `docs/STATUS.md`, `docs/AUDIT.md`, `docs/NEURO_COMPATIBILITY.md` и `docs/USER_GUIDE.md`.
2. Не изменяй `C:\Ai\Neuro`, production `Neuro_At_Home`, его `data/settings.json`, модель, голос, аватара или tools.
3. Не устанавливай зависимости и не скачивай модели скрытно. Перед каждым большим скачиванием назови источник, примерный размер и получи согласие пользователя.
4. Не запускай реальное обучение, merge или F5 автоматически. Сначала маленькие технические файлы и явное подтверждение.
5. Не выключай reasoning: никаких `--reasoning off`, `enable_thinking=false`, `reasoning_effort=none` и аналогов.
6. Не останавливай чужие процессы. Попроси пользователя выгрузить модель Neuro через её интерфейс.
7. После трёх одинаковых ошибок остановись и отчитайся, а не меняй бесконтрольно версии пакетов.

## 1. Базовая проверка без ML-загрузок

В отдельной папке репозитория выполни:

```bat
git status
py -3.11 -c "import sys, tkinter; print(sys.version); print('Tk', tkinter.TkVersion)"
ffmpeg -version
ffprobe -version
nvidia-smi
py -3.11 -m compileall -q neuro_trainer tests
py -3.11 -m unittest discover -s tests -v
```

Ожидание по облачному эталону: **53 теста**. На Windows число может отличаться только при явном документированном platform skip; падения не скрывать.

Затем:

```bat
NeuroTrainingStudio.cmd
```

Проверь в реальном окне:

- все семь вкладок открываются;
- длинные страницы прокручиваются;
- быстрое переключение вкладок не создаёт TclError;
- workspace выбирается и сохраняется после перезапуска;
- оборудование отображается без выдуманных значений.

Приложение можно закрыть. До этого шага никаких новых пакетов не требуется.

## 2. Отдельные окружения

Не смешивай WhisperX, Unsloth и F5-TTS в одном venv. Ниже — отправные команды, а не разрешение на скрытую установку. Сначала проверь актуальные официальные инструкции, покажи пользователю размер и получи согласие.

### 2.1. WhisperX

Предпочтительно Python 3.12 и CUDA 12.8 для RTX 50:

```bat
uv venv .venvs\whisperx --python=3.12
uv pip install --python .venvs\whisperx\Scripts\python.exe whisperx
uv pip install --python .venvs\whisperx\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venvs\whisperx\Scripts\python.exe -c "import torch, whisperx; print(torch.__version__, torch.cuda.is_available())"
```

Если версии конфликтуют, не подбирай downgrade вслепую: зафиксируй ошибку и сверься с актуальным WhisperX README.

Для diarization пользователь должен принять условия соответствующей pyannote-модели на Hugging Face и сам задать token только в текущем процессе/поле приложения. Не записывай token в Git, логи или отчёт:

```bat
set HF_TOKEN=...
```

Сначала проверь CPU (`int8`), затем CUDA (`float16`). Поле «Python WhisperX» должно указывать на `.venvs\whisperx\Scripts\python.exe`.

### 2.2. Unsloth / QLoRA

```bat
uv venv .venvs\unsloth --python=3.12
uv pip install --python .venvs\unsloth\Scripts\python.exe -U vllm --torch-backend=cu128
uv pip install --python .venvs\unsloth\Scripts\python.exe unsloth unsloth_zoo bitsandbytes datasets trl peft accelerate transformers
.venvs\unsloth\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Перед скачиванием Qwen3-8B покажи пользователю ожидаемый объём и оставшееся место. Проверь, что `FastLanguageModel.from_pretrained`, `get_peft_model`, `SFTTrainer` и `SFTConfig` принимают параметры из `workers/train_worker.py` именно в установленных версиях.

### 2.3. F5-TTS — только по запросу пользователя

Необязательный отдельный venv:

```bat
git clone https://github.com/SWivid/F5-TTS.git external\F5-TTS
uv venv .venvs\f5 --python=3.11
uv pip install --python .venvs\f5\Scripts\python.exe torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venvs\f5\Scripts\python.exe -e external\F5-TTS
.venvs\f5\Scripts\python.exe -c "from f5_tts.api import F5TTS; import inspect; print(inspect.signature(F5TTS)); print(inspect.signature(F5TTS.infer))"
```

Pretrained-веса F5 имеют отдельное некоммерческое ограничение. Права на исходный голос и запись подтверждает пользователь. RVC и voice fine-tuning не выполнять.

### 2.4. yt-dlp для YouTube-ссылок

Установи yt-dlp из официального источника только после согласия пользователя, например в отдельное окружение:

```bat
uv venv .venvs\ytdlp --python=3.12
uv pip install --python .venvs\ytdlp\Scripts\python.exe yt-dlp
.venvs\ytdlp\Scripts\yt-dlp.exe --version
```

Укажи этот executable в поле `yt-dlp` на вкладке «Записи» или добавь его в PATH. Проверь одну публичную ссылку, которую пользователь вправе сохранить:

1. Вставь URL и нажми «Проверить и скачать».
2. Убедись, что до скачивания показаны название, канал, длительность и оценка размера.
3. Подтверди загрузку и проверь медиафайл, hash, `source_url`, uploader и `<id>.source.json`.
4. Убедись, что `--ignore-config`, `--no-cookies`, `--no-cookies-from-browser` и `--no-playlist` используются; никаких cookies или обхода ограничений.
5. Проверь отмену и повторное скачивание, затем извлечение WAV через FFmpeg.

Не проверяй приватные, возрастные, DRM, playlist или live-потоки: приложение должно их отклонить.

## 3. Реальный маленький workflow

Используй запись 5–15 секунд, которую пользователь вправе обрабатывать. Не начинай с архива стримов.

### 3.1. Импорт и FFmpeg

1. «Записи» → добавить маленький файл.
2. Проверь, что оригинальный файл не изменился, копия находится в `workspace/recordings`, SHA-256 совпадает.
3. «Обработка» → «Извлечь аудио».
4. Проверь `workspace/audio/<id>.wav`: mono, 16 kHz, непустой, проигрывается.
5. Повтори задачу через UI и убедись, что журнал и статус обновляются.

### 3.2. Настоящий WhisperX

1. Выбери Python WhisperX, CPU и введи HF token для diarization.
2. Запусти «WhisperX + говорящие».
3. Проверь `workspace/transcripts/<id>.json`: текст, start/end, speaker labels.
4. Проверь, что token отсутствует в command line, JSON и `workspace/logs`.
5. Повтори на CUDA, если CPU прошёл успешно. Если CUDA не помещается, останься на CPU и зафиксируй это, а не выгружай чужие модели сам.

### 3.3. Ручная разметка и датасет

1. Назначь роли вручную; не доверяй `SPEAKER_00` автоматически.
2. Отметь только одну целевую реплику `neuro` как verified.
3. Проверь, что в `train.jsonl` assistant — именно она, а не Vedal/guest/Evil.
4. Проверь отсутствие viewer private handles, дубликатов и автоматических объявлений.
5. Для реального split используй минимум два маленьких стрима и убедись, что один стрим не попал одновременно в train и eval.
6. Проверь `examples/protocol_examples.jsonl` через «Проверить protocol JSONL…» и убедись, что manifest содержит `protocol_examples: 2`.

Для настоящего первого обучения подготовь отдельно 1000–2000 проверенных примеров. Маленький технический датасет используй только для smoke test.

## 4. Настоящий QLoRA

1. Закрой Neuro и все другие GPU-задачи, проверь VRAM/RAM/диск.
2. Выбери технический датасет и новую output-папку, Python Unsloth.
3. Начальные параметры: context 2048, accumulation 8, rank 16, alpha 32, LR `1e-4`, одна эпоха, batch 1.
4. Подтверди загрузку базовой модели явно.
5. Проверь реальные шаги, loss, checkpoint и журнал. Не считай задачу успешной только по появлению процесса.
6. На новом pilot проверь «Остановить»: сначала cooperative stop и сохранение, затем «Resume latest». Сравни номер checkpoint и продолжение с него.
7. Если OOM — используй «Fallback 1024/r8», закрой GPU-приложения и повтори только после разрешения пользователя. Не повышай контекст до 4096+ без отдельного замера.

Сохрани: `training_config.json`, `manifest.json` датасета, checkpoint, `adapter/adapter_config.json`, лог и фактическое время/VRAM.

## 5. Merge, GGUF и сравнение

1. Экспортируй LoRA и проверь hashes в `manifest.json`.
2. Перед merge проверь RAM и свободный диск. Запусти «Merge + GGUF…» только с разрешения пользователя.
3. Проверь существование GGUF и его hash. Статус `converted_not_tested` не означает работоспособность.
4. Укажи реальный `llama-server.exe` и выполни «Проверить GGUF…»:
   - `/health` успешен;
   - реальный ответ непустой;
   - reasoning приходит отдельно от content;
   - нет `<think>` в видимом ответе;
   - после проверки llama-server завершён.
5. В «Сравнение» используй оригинальный Qwen3-8B GGUF и fine-tuned GGUF с одинаковыми prompts. Убедись, что одновременно загружена только одна модель.
6. Запусти protocol suite. Он проверяет только генерацию CALL и follow-up на mock-результате; реальные tools при этом не выполняются.

## 6. Отдельная проверка в Neuro At Home

Не изменяй production автоматически. Только с разрешения пользователя и после резервной копии:

1. Выгрузи модель штатным интерфейсом Neuro.
2. Сохрани копию `C:\Ai\Neuro\data\settings.json` и запиши прежний `model_path`.
3. Сделай отдельный тестовый профиль/копию настроек. Для Qwen3-8B явно `vision=false`; старый Qwen3.8 mmproj не использовать.
4. Укажи merged GGUF и перезапусти llama-server через Neuro.
5. Проверь обычный ответ, окно «Мысли», отсутствие reasoning в истории/голосе, ACT/DELAY, разрешённые inline CALL и web tool loop с вопросами разрешений.
6. Убедись, что неизвестный CALL не выполняется, а настоящие CALL проходят только через существующий `CapabilityExecutor`.
7. Не выполняй произвольный сгенерированный код.
8. Откати `model_path` и settings, перезапусти Neuro и проверь исходную модель.

Полную совместимость отмечай только с перечнем фактически пройденных проверок. Если зрение не проверено, прямо укажи `vision: not available / not tested`.

## 7. F5 zero-shot — необязательно

1. Получи подтверждение прав и некоммерческого использования.
2. Используй чистый референс 5–15 секунд и точный transcript.
3. Проверь один короткий английский и один русский текст, если выбранный F5 поддерживает их.
4. Сохрани WAV и metadata. Оцени тембр только прослушиванием пользователя; не заявляй сходство сам.
5. Не запускай voice fine-tuning и не распространяй голосовую модель.

## 8. Что вернуть пользователю

Дай короткий русский отчёт по этапам:

- команда/кнопка и что именно проверено;
- PASS/FAIL/BLOCKED с доказательством;
- версии Python, Torch, WhisperX, Unsloth, PEFT/TRL, llama.cpp и F5;
- фактические VRAM/RAM/диск и время обучения;
- пути к manifest, logs, evaluation и validation;
- известные ошибки без скрытия traceback;
- что осталось непроверенным.

Не пиши «всё работает», если реальные модели или Neuro integration не проверены. Не добавляй токены, приватные записи, viewer data или содержимое весов в отчёт/Git. Новые исправления делай отдельными маленькими коммитами с тестами; production Neuro At Home не трогай.
