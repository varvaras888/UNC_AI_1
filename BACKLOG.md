# Бэклог Feature Importance Bias Lab

История ниже восстановлена по веткам, коммитам и отчётам проекта. Статус
отражает наличие результата в рабочей версии. Ссылки на коммиты и ветки
сохраняют происхождение работы.

| Задача | Ответственный | История и результат | Статус |
|---|---|---|---|
| Организовать исследование и интегрировать MVP | Варвара Семисотова, Team Lead | Базовая структура, объединение экспериментов с интерфейсом, слияние изменений команды. [Интеграция MVP](https://github.com/varvaras888/UNC_AI_1/commit/48965d5) · [PR #12](https://github.com/varvaras888/UNC_AI_1/pull/12) · [PR #14](https://github.com/varvaras888/UNC_AI_1/pull/14) | Готово |
| Подготовить Cleveland, синтетические признаки и диагностику связей | Мария Плеханова, Data Engineer | Исходные данные, разбиение, заполнение пропусков и настройка генератора по train, Pearson, Spearman и ΦK. [Подготовка](https://github.com/varvaras888/UNC_AI_1/tree/data-engineer/heart-disease-preparation) · [Анализ зависимостей](https://github.com/varvaras888/UNC_AI_1/tree/data-engineer-phik) | Готово |
| Обучить леса, измерить важности и экспортировать результаты | Екатерина Деткина, ML Engineer | E00, три метода, пять парных seed, линейная сетка, шум и нелинейные условия. [MDI-OOB](https://github.com/varvaras888/UNC_AI_1/commit/334a4d4) · [Цикл обучения и экспорта](feature-importance-bias-lab/src/run_experiments.py) | Готово |
| Сопоставить два эффекта, оценить разброс, интерпретировать методы | Виктория Кудрина, ML Researcher | 14 пар сценариев, контроль по seed и кардинальности, первоисточники, ноутбук. [Ветка исследования](https://github.com/varvaras888/UNC_AI_1/tree/ml-researcher) · [Парные таблицы](feature-importance-bias-lab/research/contrasts.csv) | Готово, интегрировано из `ml-researcher` |
| Проверить расчёты и воспроизводимость | Александра Широкова, ML QA | Независимый пересчёт качества для 20 переобученных моделей и тесты повторов. QA-01 и QA-02 зафиксировали расхождения в CSV сайта. [Коммит QA](https://github.com/varvaras888/UNC_AI_1/commit/2cc5309) · [Аудит повторов](feature-importance-bias-lab/experiments/QA_REPEAT_AUDIT.md) | Готово, интегрировано из `ml-qa` |
| Визуализировать сценарии, метрики, ранги и зависимости | Арина Улитина, Frontend Developer | Streamlit, Plotly, Seaborn, фильтры, сравнительные таблицы и проверки интерфейса. [Отчёт разработчика](feature-importance-bias-lab/FRONTEND_REPORT.md) · [Ветка интерфейса](https://github.com/varvaras888/UNC_AI_1/tree/Frontend-Developer) | Готово |
| Собрать карту рангов и устранить QA-01/QA-02 | Интеграция исследовательской версии | Карта девяти условий с тремя методами. Локальные CSV сайта и копии курса сверяются с результатами экспериментов. [Карта](feature-importance-bias-lab/research/age_rank_map.csv) · [Регрессионная проверка](feature-importance-bias-lab/tests/test_sensitivity.py) | Готово в рабочей копии |
| Проверить устойчивость при смене разбиения | Интеграция исследовательской версии | Пять стратифицированных разбиений, общий латентный шум для сравнимых условий, групповая PI. [Протокол и результаты](feature-importance-bias-lab/research/sensitivity/README.md) | Готово в рабочей копии |
| Проверить переносимость на другую кардиологическую когорту | Исследовательское продолжение | Понадобится набор с фактическими измерениями сравниваемых биомаркеров и отдельным планом валидации. | Открыто |

## Проверка результатов

При подготовке защиты добавлены [прямое сравнение рангов](feature-importance-bias-lab/src/rank_distance.py), [повторное обучение для демонстрации](feature-importance-bias-lab/src/demo.py) и [офлайн-версия защиты](feature-importance-bias-lab/defense/index.html). При подготовке кода и текста использован ИИ. Сверка расчётов описана в [протоколе](feature-importance-bias-lab/defense/README.md). До выступления остаётся провести общую репетицию с таймером и проверить ответы каждого участника.

Результаты рассчитаны локально в Python на данных Cleveland.
Карта строится из сохранённых рангов,
одноимённые CSV курса сверяются побайтово, групповая перестановка проверяется
на примере с заранее рассчитанным падением ROC-AUC. Отдельно сохранён
[независимый аудит ML QA](feature-importance-bias-lab/experiments/QA_REPEAT_AUDIT.md).

## Сверенные ветки

Проверены все видимые ветки командного репозитория и форка, а также все
локальные ссылки рабочего клона. Для интеграции использованы профильные
результаты следующих версий.

| Ветки | Что в них находится |
|---|---|
| Командные `main`, `integration/final-mvp`, `ml-engineer-assistant` | Состояния интеграции MVP, исходный эксперимент и QA основного прогона. Удалённая `main` при сверке — `83fb1fa`. |
| Командные `ml-researcher`, `ml-qa` | Парные сравнения и отдельный аудит. Использованы версии `de9a2ff` и `2cc5309`. |
| Командные `Frontend-Developer`, `backup/Frontend-Developer`, `ML-Engineer`, `data-engineer-phik`, `data-engineer/heart-disease-preparation` | История реализации интерфейса, ML и подготовки данных. Результаты промежуточных версий пересекаются с интегрированной серией. |
| Локальные `main`, `ml-researcher`, `ml-engineer-assistant` | Снимки MVP и исследования, текущая рабочая ветка с лабораторией и курсом CardioRank. |
| Локальные `work/backup-ml-qa-f45d4b6`, `work/data-ml-qa`, `work/split-ml-qa`, `work/backup-research-7db80c8`, `work/research-final` | Резервные снимки и промежуточная интеграция QA и исследования. |
| Локальные `work/site-publication-split`, `work/cardiorank-pages`, ссылка `cardiorank-fork/ml-engineer-assistant` | Отдельные снимки статической публикации и курса. |
| Форк `kdtkn/UNC_AI_1`: `main`, `Frontend-Developer`, `ML-Engineer`, `data-engineer/heart-disease-preparation`, `ml-researcher`, `ml-engineer-assistant` | Первые пять совпадают с проверенными версиями или отстают от них. В удалённой `ml-engineer-assistant` форка также найден коммит публикации CardioRank. |
