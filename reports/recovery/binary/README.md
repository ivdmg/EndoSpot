# Пакет бинарной диагностики

Из корня проекта в окружении v3 выполнить:

```sh
shasum -a 256 -c reports/recovery/binary-design.sha256
shasum -a 256 -c reports/v3/SHA256SUMS
.venv/bin/python ml/recovery/train_binary.py
.venv/bin/python ml/recovery/check_binary.py
.venv/bin/python ml/recovery/curves.py
.venv/bin/python ml/recovery/summarize.py
shasum -a 256 -c reports/recovery/binary/SHA256SUMS
```

Роли исследований закреплены в binary-roles.csv. Для инференса создать модель через `model_for("yolo", 1).eval()` из ml/v2/run_joint.py и загрузить state dict файла `<class_id>-<variant>.pt`. Порядок выходов состоит из одного указанного class_id. Использовать RGB letterbox bilinear, /255, размер 224 или 320 по имени варианта, sigmoid и порог из metrics.csv. Имя варианта, выбранного на калибровочных исследованиях, хранится в selection.json. Веса в *.pt относятся к лучшим эпохам каждой ветви. Порядок имён совпадает с журналами показов.

Файл *-draws.csv содержит шаг, позицию и индекс входной таблицы, SHA, источник, группу, эталон и ID серии. В *-checkpoint.csv сохранён префикс до выбранной эпохи. Строка Galar присоединяется к номеру кадра через SHA в binary-roles.csv. exposure.csv содержит числители и знаменатели фактического охвата. Серии Kvasir не размечены, поэтому для этой коллекции используются группы записей. curves.csv хранит AP на калибровочных исследованиях и BCE последнего батча каждой эпохи.

predictions.csv.gz хранит прогнозы всех вариантов на проверке и их пороги, PR в pr.csv.gz. Таблица metrics.csv содержит наблюдённый и взвешенный расчёт на одинаковой поддержке. Baseline AP — распространённость, столбец prevalence. Ordinary FPR — доля ложных срабатываний среди кадров с явными нулями всех патологий. Kvasir является положительным вспомогательным материалом. Оценка штатных Galar нулей учитывает авторские метки.

Открыть notebooks/06-binary-recovery.ipynb в Jupyter с ядром проекта. Проверены код ячейки, обработчик и выборка для обоих классов во всех четырёх срезах в отдельном процессе Python. Headless nbconvert завис на обмене с ядром, поэтому сохранён исходный notebook без встроенных результатов.
