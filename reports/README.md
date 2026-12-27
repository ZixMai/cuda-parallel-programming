# Отчёты и измерения

[Сверка с ТЗ, результаты проверок и материалы для сдачи](REVIEW.md)

ЛР 1 уже сдана. Для пересборки остальных работ из корня проекта используйте следующую команду.

```bash
python3 reports/build_reports.py --lab 2 --lab 3 --lab 4 --lab 5 --lab 6 --coursework
```

| Работа | Исходник отчёта | Сырые измерения | Программа |
| --- | --- | --- | --- |
| ЛР 1, возведение в квадрат | `lab1/report.tex` | `lab1/data/sweep.csv` и повтор `sweep_repeat.csv` | `main.cu` (не изменён), `benchmark.cu` |
| ЛР 2, Превитт | `lab2/report.tex` | `lab2/data/sweep_checker.csv` и `lab2/data/sweep.csv` | `lab2_prewitt.cu`, `lab2_benchmark.cu` |
| ЛР 3, спектральный угол | `lab3/report.tex` | `lab3/data/sweep.csv` | `lab3_spectral_angle.cu`, `lab3_benchmark.cu` |

## Постоянная сетка в ЛР 2 и 3

| Работа | Сетка блоков | Потоки в блоке | Шаг обхода | Основные замеры |
| --- | --- | --- | --- | --- |
| [ЛР 2, вариант 6](../lab2_prewitt.cu) | 8×32 | 32×8 | 256 по осям или 65 536 по индексу | [fixed.csv](lab2/data/fixed.csv) |
| [ЛР 3, вариант 4](../lab3_spectral_angle.cu) | 256 | 256 | 65 536 по индексу | [fixed.csv](lab3/data/fixed.csv) |

При всех 11 разрешениях запускаются 65 536 потоков. Для сравнения размеров используйте таблицу 1 в каждом отчёте. В таблице 3 основная конфигурация ЛР 2 отмечена как C8, ЛР 3 - как C5.

- В ЛР 2 каждая из восьми строк блока образует один варп. Если ширина кратна 32, варп обрабатывает 32 соседних пикселя строки. Иначе он может перейти на следующую строку. Неполной остаётся максимум одна группа пикселей на всё изображение.
- В `lab2/data/sweep_checker.csv` хранятся замеры C8. Семь контрольных пар в `lab2/data/sweep.csv` включают C5 с прежним блоком 16×16. В ЛР 3 основная серия по-прежнему входит в `sweep.csv`. В обеих работах три дополнительные сетки измерены в `sweep_large.csv`.

В [папке курса](https://drive.google.com/drive/folders/1MkzitETqd42tIzvR98dEJmVcBUCJYOTn) доступны лекции. Для сверки формата, вариантов и примеров использованы открытые копии [задания 2](https://github.com/mosikk/MAI-Programming-of-Graphic-Processors/blob/master/lab2/pgp_lab2_task.pdf) и [задания 3](https://github.com/mosikk/MAI-Programming-of-Graphic-Processors/blob/master/lab3/pgp_lab3_task.pdf). В них указана размерность сетки. Размеры сетки и блока для сравнения выбраны в проекте.

### Как повторить проверку и измерения в Fedora

Из корня проекта соберите программы в Release и запустите тесты на примерах заданий и размерах с неполным последним проходом.

```bash
b="$HOME/.cache/CUDAlabs/grid23-release"
cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build "$b" --target lab2_prewitt lab2_benchmark lab3_spectral_angle lab3_benchmark -j 3
ctest --test-dir "$b" -R '^lab[23]_io$' --output-on-failure
```

Эти команды сохраняют новые серии во временном каталоге и оставляют замеры отчётов без изменений.

```bash
out="$(mktemp -d)"
echo "$out"
"$b/lab2_benchmark" "$out/lab2/sweep.csv"
"$b/lab3_benchmark" "$out/lab3/sweep.csv"
```

При обновлении результатов заменяйте `sweep.csv`, `sweep_large.csv` и для ЛР 2 также `sweep_checker.csv` вместе. Перед сборкой проверьте описание оборудования и числа в выводах. Скрипт подготовки данных проверяет размеры изображений, постоянство каждой пары запуска и результаты вычислений.

```bash
python3 reports/prepare_data.py --lab 2 --lab 3
python3 reports/build_reports.py --lab 2 --lab 3
```

[Счётчики памяти и ветвлений для ЛР 4, 5 и 6. Профили, таблицы и повторение измерений](COUNTERS.md)

## Fedora 44

Запускайте команды из корня проекта. Для сборки отчётов нужны Python 3 и XeLaTeX из TeX Live с русским Babel, шрифтами CM Unicode, Listings и PGFPlots. Скрипт проверяет файлы в ZIP и дважды запускает XeLaTeX в каталоге распакованного архива.

```bash
python3 reports/build_reports.py --lab 2
```

Без параметров скрипт собирает все лабораторные работы, включая сданную ЛР 1. В новых исходниках TeX для полужирного и курсивного начертания в листингах укажите файлы шрифтов явно.

```tex
\setmonofont{cmuntt}[Extension=.otf,BoldFont=cmuntb,ItalicFont=cmunit,BoldItalicFont=cmuntx]
```

Для проверки доступа к счётчикам GPU запустите в графическом сеансе тест CUDA и OpenGL под Nsight Compute.

```bash
cmake -S . -B "$HOME/.cache/CUDAlabs/lab6-release" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$HOME/.cache/CUDAlabs/lab6-release" --target lab6_interop_check
ncu --set basic --launch-count 1 "$HOME/.cache/CUDAlabs/lab6-release/lab6_interop_check"
```

При успешной проверке программа выводит `PASS`, а профилировщик показывает таблицу метрик. Для замеров в отчётах запускайте бенчмарки отдельно от профилировщика.

## Windows

Собирать в **Release** через CMake в окружении Visual Studio Developer Command Prompt. На данном компьютере с MSVC 19.50 для проверки компилятора в CMake помогает `-DCMAKE_TRY_COMPILE_CONFIGURATION=Release`; затем:

```powershell
cmake -S . -B build-labs-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build build-labs-release --target lab2_prewitt lab2_benchmark lab3_spectral_angle lab3_benchmark
./build-labs-release/lab2_benchmark.exe reports/lab2/data/sweep.csv
./build-labs-release/lab3_benchmark.exe reports/lab3/data/sweep.csv
python reports/prepare_data.py --lab 2 --lab 3
python reports/lab2/create_example.py
python reports/lab3/create_example.py
python reports/build_reports.py --lab 2 --lab 3
```

Скрипт `build_reports.py` пересобирает ZIP выбранных ЛР, извлекает их во временную папку и
компилирует PDF из распакованных исходников. В Windows скрипт сначала проверяет
`.texlive/tectonic.exe`. Для поиска в `PATH` приоритет имеет `xelatex`, затем `tectonic`.
Компилятор можно выбрать через `--engine ПУТЬ`. В Overleaf выберите XeLaTeX.
Если просмотрщик удерживает `report.pdf`, актуальная версия сохраняется рядом
под именем `report-updated.pdf`; после закрытия просмотра повторите сборку.

Вызов программы ЛР 2: две строки на стандартном вводе (путь входного и путь выходного бинарного RGBA-файла). Скрипт `create_example.py` генерирует проверяемый пример и PNG для иллюстрации.

В ЛР 2 и 3 измеряется медиана времени вычислений. CUDA Events охватывают запуск ядра, а `steady_clock` измеряет цикл CPU. Создание входа, выделение памяти, передача данных, сравнение ответов и ввод-вывод исключены. Скрипт `prepare_data.py` получает таблицы и данные графиков непосредственно из исходных CSV.

После изменения отчёта выполните `python reports/build_reports.py --lab N`. Для курсовой используйте `--coursework`. Скрипт создаёт ZIP и собирает PDF из распакованных исходников. В Overleaf загрузите ZIP как новый проект и выберите XeLaTeX.
