# EndoSpot · аудит данных 01 · 28.11.2026

Проверены 25 737 выбранных PNG Galar Dresden из 60 исследований. Смещения между именем PNG и строкой авторской разметки не обнаружено. Из 13 255 доступных train PNG модель v3 получила 4 817 уникальных PNG Galar за 8 682 предъявления. Группы, метки и резерв 61–80 сохранены.

## Привязка PNG и разметки

Для каждого выбранного файла сверены путь, член архива, study_id и frame в имени, размер, CRC32 и все доступные авторские метки. Ключ — пара study_id и frame. Множества номеров кадра в CSV и индексе архива совпали для всех 60 исследований. Контрольное смещение на 0 строк дало 629 978 сравнений известных значений и 0 несовпадений. Смещения −2, −1, +1 и +2 строки дали соответственно 6 671, 5 461, 5 213 и 6 484 несовпадения. Отсутствие технического смещения не устанавливает клиническую точность границ разметки.

| Модальный шаг frame | Исследования | Строки CSV | Разрывы обычного шага | Максимальный скачок frame |
|---:|---:|---:|---:|---:|
| 1 | 22 | 2 750 514 | 5 | 8 |
| 5 | 38 | 528 470 | 17 | 380 |

Единица frame — номер исходного кадра, как в имени PNG. При шаге 5 frame = 5 × index во всех строках 38 исследований. Окна заданы в соседних строках CSV и разности номеров кадров. Без подтверждённого FPS или временных меток длительности в секундах не определены. [Описание авторов](https://doi.org/10.1038/s41597-025-05112-7) · [Шаг по исследованиям](galar-timeline.csv) · [Проверка смещения](galar-offset-check.csv)

## Случайные примеры и переходы

Для каждого класса и каждой части, seed 20261128, взяты до трёх положительных кадров из разных случайно выбранных положительных исследований и один явный ноль, если доступен. При отсутствии положительных показаны доступные нули и неизвестные. Всего 196 центров, 66 листов. В окне до двух строк по каждую сторону от центра. У 212 из 776 соседних позиций доступен PNG из основной или пилотной поставки. Для остальных указаны исходные метки и номера, изображение отсутствует в локальном наборе.

В авторских CSV найдены 34 903 перехода известной метки на обычном шаге. Один переход между кадрами может учитываться у нескольких классов. Для 4 399 переходов доступны оба PNG, ни у одной такой пары с изменившейся меткой не совпал SHA-256 декодированных пикселей. Для шести приоритетных классов есть отдельный лист с парами 0→1 или 1→0 по обеим частям.

**Требуется экспертная проверка.** Ангиоэктазия 12/29850 — одиночная единица в окне 0,0,1,0,0, соседние PNG отсутствуют. Для сравнения, 7/30960 — пять последовательных единиц и все пять PNG доступны. Эритема 18/1385→1390 — переход 0→1 при визуально близких соседних кадрах. Эрозия 52/4774 — начало положительной серии после нулей. Экспертный статус отмечен в индексе примеров. Исходные метки сохранены.

[Индекс примеров, пути и члены архивов](galar-examples.csv) · [Окна с исходными метками и путями](galar-example-neighbors.csv) · [Все переходы](galar-transitions.csv) · [Пары PNG](galar-local-transitions.csv) · [Лист переходов](galar-sheets/paired-transitions.png)

## Полный кадр и фактический вход 224

Выбранная конфигурация v3 использует YOLO и 224×224. Листы используют тот же tensor() из ml/main.py, RGB, билинейное приведение к 224, CHW float32 и /255. Дополнительной нормализации у YOLO нет. При обучении возможен горизонтальный флип. Показан вход без флипа, как на validation. Оригиналы квадратные, 15 433 размером 512×512 и 10 304 размером 336×336. Деталь шириной 4 исходных пикселя занимает примерно 1,75 или 2,67 пикселя соответственно.

Lossless-лист показывает оригиналы в нативном масштабе, вход 224 и его увеличение ближайшим соседом. На 12/29850 маленький красноватый участок внизу остаётся видимым, его внутренняя детализация сглаживается. На 18/1390 тонкие линии вокруг блика различимы хуже. На 51/25750 светлая полоса остаётся, мелкая окружающая текстура ослабевает. На 12/1615 и 52/4774 крупные структуры сохраняются, тонкие границы сглажены. Такие различия подтверждают потерю мелкой текстуры. Без экспертных рамок или точек доля сохранённых клинически значимых очагов неизвестна. [Нативный оригинал и вход 224](galar-sheets/native-vs-224.png)

## Покрытие эпизодов

Эпизод — непрерывная серия единиц одной метки в одном исследовании при модальном шаге frame. Ноль, неизвестная метка или скачок обычного шага заканчивает серию. Всего 17 554 серии исходной разметки. Этот подсчёт может делить один клинический очаг на несколько серий. Сопоставление best-batches.csv с Development() подтверждает фактические предъявления за весь запуск, включая эпохи после сохранения лучшего checkpoint.

| Класс | Train PNG / эпизоды / исследования | Показано v3, уникальные PNG / эпизоды / исследования | Validation PNG / эпизоды / исследования |
|---|---:|---:|---:|
| ulcer | 370 / 172 / 10 | 244 / 124 / 10 | 351 / 78 / 3 |
| polyp | 795 / 329 / 21 | 342 / 203 / 21 | 140 / 45 / 3 |
| erosion | 1024 / 506 / 30 | 472 / 322 / 30 | 743 / 265 / 7 |
| erythema | 478 / 141 / 17 | 278 / 109 / 17 | 79 / 14 / 3 |
| angiectasia | 493 / 274 / 23 | 206 / 153 / 23 | 166 / 40 / 7 |
| lymphangiectasia | 496 / 198 / 18 | 234 / 126 / 18 | 519 / 177 / 9 |

[Серии с границами](galar-episodes.csv) · [Покрытие всех классов в обеих частях](galar-episode-support.csv) · [Фактическое покрытие v3 по классам](galar-v3-episode-exposure.csv)

## Адресный план пополнения

1. Для язвы, полипа, эрозии, эритемы, ангиоэктазии и лимфангиэктазии сначала расширить фактическое покрытие имеющихся train-эпизодов. Сравнить середины и границы. Для мелких деталей подготовить экспертную панель с рамками или точками из существующих PNG. Использовать одинаковые случаи и бюджет для 224 и большего разрешения.
2. Закрыть провалы компактного отбора в уже закреплённых validation-исследованиях. Исходно z-line есть в 4 исследованиях, привратник в 10, илеоцекальный клапан в 9. В основном отборе осталось 1, 4 и 6 соответственно. Догружать положительные серии для отдельной диагностической панели. Основную взвешенную validation использовать с её исходными вероятностями включения.
3. Искать независимые записи с явными положительными и отрицательными метками для инородного тела, гематина, ВЗК, рака и большого дуоденального сосочка. В validation поддержка составляет соответственно 1, 2, 0, 0 и 0 исследований. Рак имеет один положительный train PNG. Метки обзора доступны лишь в одном validation-исследовании. Для эзофагита, варикоза и целиакии в Dresden положительных нет. Для свежей крови, чистой нормальной слизистой, гельминтов и исходного Kvasir reduced mucosal view нужны совместимые определения и подтверждённые ID. [Реестр кандидатов и ограничений](../../datasets/galar/prepared/audit.md)

Новые архивы не загружались. Проверка verify.py повторно прошла, включая декодирование, SHA-256, размер и CRC32 всех 25 737 PNG. Проект занимает около 23,55 ГБ, лимит 115 ГБ соблюдён. Для воспроизведения из корня выполнить .venv/bin/python scripts/data/galar/recovery_audit.py. Для повторной проверки исходной поставки выполнить GALAR_OUTPUT=datasets/galar/main .venv/bin/python scripts/data/galar/verify.py.

## Контактные листы по классам

| Класс | Train | Validation |
|---|---|---|
| ulcer | [Лист](galar-sheets/ulcer-train.jpg) | [Лист](galar-sheets/ulcer-validation.jpg) |
| polyp | [Лист](galar-sheets/polyp-train.jpg) | [Лист](galar-sheets/polyp-validation.jpg) |
| galar_active_bleeding | [Лист](galar-sheets/galar_active_bleeding-train.jpg) | [Лист](galar-sheets/galar_active_bleeding-validation.jpg) |
| galar_blood | [Лист](galar-sheets/galar_blood-train.jpg) | [Лист](galar-sheets/galar_blood-validation.jpg) |
| erythema | [Лист](galar-sheets/erythema-train.jpg) | [Лист](galar-sheets/erythema-validation.jpg) |
| erosion | [Лист](galar-sheets/erosion-train.jpg) | [Лист](galar-sheets/erosion-validation.jpg) |
| angiectasia | [Лист](galar-sheets/angiectasia-train.jpg) | [Лист](galar-sheets/angiectasia-validation.jpg) |
| ibd | [Лист](galar-sheets/ibd-train.jpg) | [Лист](galar-sheets/ibd-validation.jpg) |
| foreign_body | [Лист](galar-sheets/foreign_body-train.jpg) | [Лист](galar-sheets/foreign_body-validation.jpg) |
| esophagitis | [Лист](galar-sheets/esophagitis-train.jpg) | [Лист](galar-sheets/esophagitis-validation.jpg) |
| varices | [Лист](galar-sheets/varices-train.jpg) | [Лист](galar-sheets/varices-validation.jpg) |
| blood_hematin | [Лист](galar-sheets/blood_hematin-train.jpg) | [Лист](galar-sheets/blood_hematin-validation.jpg) |
| celiac | [Лист](galar-sheets/celiac-train.jpg) | [Лист](galar-sheets/celiac-validation.jpg) |
| cancer | [Лист](galar-sheets/cancer-train.jpg) | [Лист](galar-sheets/cancer-validation.jpg) |
| lymphangiectasia | [Лист](galar-sheets/lymphangiectasia-train.jpg) | [Лист](galar-sheets/lymphangiectasia-validation.jpg) |
| good_view | [Лист](galar-sheets/good_view-train.jpg) | [Лист](galar-sheets/good_view-validation.jpg) |
| galar_reduced_view | [Лист](galar-sheets/galar_reduced_view-train.jpg) | [Лист](galar-sheets/galar_reduced_view-validation.jpg) |
| no_view | [Лист](galar-sheets/no_view-train.jpg) | [Лист](galar-sheets/no_view-validation.jpg) |
| bubbles | [Лист](galar-sheets/bubbles-train.jpg) | [Лист](galar-sheets/bubbles-validation.jpg) |
| dirt | [Лист](galar-sheets/dirt-train.jpg) | [Лист](galar-sheets/dirt-validation.jpg) |
| z_line | [Лист](galar-sheets/z_line-train.jpg) | [Лист](galar-sheets/z_line-validation.jpg) |
| pylorus | [Лист](galar-sheets/pylorus-train.jpg) | [Лист](galar-sheets/pylorus-validation.jpg) |
| ampulla_of_vater | [Лист](galar-sheets/ampulla_of_vater-train.jpg) | [Лист](galar-sheets/ampulla_of_vater-validation.jpg) |
| ileocecal_valve | [Лист](galar-sheets/ileocecal_valve-train.jpg) | [Лист](galar-sheets/ileocecal_valve-validation.jpg) |
| mouth | [Лист](galar-sheets/mouth-train.jpg) | [Лист](galar-sheets/mouth-validation.jpg) |
| esophagus | [Лист](galar-sheets/esophagus-train.jpg) | [Лист](galar-sheets/esophagus-validation.jpg) |
| stomach | [Лист](galar-sheets/stomach-train.jpg) | [Лист](galar-sheets/stomach-validation.jpg) |
| small_intestine | [Лист](galar-sheets/small_intestine-train.jpg) | [Лист](galar-sheets/small_intestine-validation.jpg) |
| colon | [Лист](galar-sheets/colon-train.jpg) | [Лист](galar-sheets/colon-validation.jpg) |
| blood_fresh | [Лист](galar-sheets/blood_fresh-train.jpg) | [Лист](galar-sheets/blood_fresh-validation.jpg) |
| normal_clean_mucosa | [Лист](galar-sheets/normal_clean_mucosa-train.jpg) | [Лист](galar-sheets/normal_clean_mucosa-validation.jpg) |
| worms | [Лист](galar-sheets/worms-train.jpg) | [Лист](galar-sheets/worms-validation.jpg) |
| reduced_mucosal_view | [Лист](galar-sheets/reduced_mucosal_view-train.jpg) | [Лист](galar-sheets/reduced_mucosal_view-validation.jpg) |
