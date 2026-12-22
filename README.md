## ИИ-ассистент для обработки GitHub Issues


`Classifier agent (clf_agent.py)`

Функция: classify(text) — принимает текст GitHub issue, классифицирует проблему и сохраняет JSON-отчёт на диск.
Инструменты: json_dump(query) — валидирует JSON и пишет его в ./issue_description.json.
Вход/выход: текст issue → файл issue_description.json с полями tags, summary, problem_class.

`Code agent (code_agent.py)`

Функция: find_problem(issue_path) — по JSON-описанию проблемы ищет код-причину бага.
Инструменты: search_code(query) — семантический поиск по ChromaDB, возвращает топ-3 фрагмента в виде file:start-end (name) + код.
Вход/выход: issue_description.json → строка JSON с полями file, function, line range, explanation.

`Output / Report agent (output_agent.py)`

Функция: make_report(issue_path) — собирает финальный отчёт для разработчика в markdown.
Инструменты: нет — чистая генерация текста.
Вход/выход: issue_report.json (описание + code_location) → markdown-строка.


<img width="350" height="572" alt="image" src="https://github.com/user-attachments/assets/e39ef24c-4db7-4f76-a6a1-1586a3c7aac6" />


## SWE-bench Lite

Режим берёт задачу из [тестового сплита SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite)
и загружает указанный в ней снимок публичного репозитория по `base_commit` во временную папку.
Агенты используют текст задачи и код этого снимка. Поиск решений в интернете, эталонный патч и данные тестов
в этот прогон не входят. Patch agent предлагает Git diff и проверяет его применимость через `git apply --check`.
Исправление считается решённым только после оценки тестами.

Установите зависимости командой `python -m pip install -r requirements.txt` и задайте `DEEPSEEK_API_KEY`
в окружении или в файле `.env`. Для первого прогона нужен доступ к Hugging Face и GitHub, а для запросов
агентов — к API модели. Git должен быть доступен в `PATH`.

### Одна задача

```powershell
python main_pipeline.py --swe-bench-lite sympy__sympy-20590
```

Команда выводит отчёт и diff, а также сохраняет JSON в `reports/`. В Streamlit (`streamlit run app.py`)
выберите «SWE-bench Lite» и введите тот же ID. Интерфейс позволяет скачать prediction в JSONL.
В локальном API (`python -m uvicorn api:app`) отправьте `POST /analyze/swe-bench-lite`
с телом `{"instance_id": "sympy__sympy-20590"}`. Ответ содержит `prediction` и `patch_error`.

### Экспорт и оценка

```powershell
python benchmark.py --solve --instance-id sympy__sympy-20590 --output predictions.jsonl
python benchmark.py --solve --repos psf/requests --limit 3 --output requests_predictions.jsonl
```

Каждая строка JSONL содержит `instance_id`, `model_name_or_path` и `model_patch`. Для задач,
на которых патч получить не удалось, `model_patch` пуст. Без фильтров `--solve` запускает весь тестовый сплит.
Прежние команды `python benchmark.py` и `python benchmark.py --full` измеряют качество локализации.

Для проверки патчей установите официальный harness SWE-bench и запустите в среде с Docker.

```powershell
python -m swebench.harness.run_evaluation --dataset_name princeton-nlp/SWE-bench_Lite --predictions_path predictions.jsonl --max_workers 1 --run_id local-lite
```

[Руководство по оценке SWE-bench](https://www.swebench.com/SWE-bench/guides/evaluation/)
