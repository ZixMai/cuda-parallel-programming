# ЛР 5, вариант 4

Для сдачи нужен [один исходник](../../lab5_odd_even.cu). Программа принимает четыре байта длины и массив знаковых 32-битных чисел. В ответе остаются только отсортированные числа. Текстовый ввод вроде `5 3 2 4 1 0` этому формату не соответствует.

## Запуск в CLion

Соберите цель `lab5_example`. Она запускает `lab5_odd_even` с бинарным примером из задания и показывает числа в читаемом виде. В терминале CLion из корня проекта доступна та же проверка.

```bash
cmake --build cmake-build-debug --target lab5_example
```

Цель `lab5_odd_even` предназначена для работы с бинарными файлами. Для проверки своего массива используйте перенаправление стандартных потоков.

```bash
cmake-build-debug/lab5_odd_even < input.bin > output.bin
od -An -td4 output.bin
```

## Сборка и тестирование в Fedora

Команды выполняются из корня проекта. Параметр архитектуры подобран для RTX 2060. Тесты требуют Python 3.9 или новее.

```bash
build="$HOME/.cache/CUDAlabs/lab5-release"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build "$build" --target lab5_odd_even lab5_benchmark
ctest --test-dir "$build" -R lab5_io --output-on-failure
python3 tests/lab5.py "$build/lab5_odd_even" --large
```

CTest выполняет 38 побайтовых сравнений и четыре проверки некорректного ввода. Опция `--large` добавляет сортировку 16 миллионов элементов и сравнение с эталоном. Эталон на Python требует дополнительной оперативной памяти.

## Измерения

Приведённые команды сохраняют новые серии в отдельный каталог. После проверки их можно использовать для обновления данных отчёта.

```bash
out=$(mktemp -d)
"$build/lab5_benchmark" "$out/sweep.csv"
"$build/lab5_benchmark" "$out/extra.csv" --extra
```

В основной серии 11 длин и семь пар запуска с фиксированным участком из 2048 чисел. Эталон для проверки строит `std::sort`. Измеряемый CPU выполняет тот же алгоритм, что и GPU. В дополнительной серии сравниваются длины участков и размеры сетки на GPU. Для `grid_mode=covering` столбец `grid` задаёт число блоков на предварительной сортировке. На слиянии это число равно числу пар в текущей фазе.

## Профилирование и отчёт

[Счётчики по запускам](data/counters.csv) · [Суммы по этапам](data/counter_totals.csv) · [Вывод ncu](profiles/counters.txt) · [Повторение замера в Fedora](../COUNTERS.md)

[Итоговый профиль](profiles/warp.ncu-repz) и [профиль до оптимизации](profiles/shared.ncu-repz) открываются в Nsight Compute. Для извлечения показателей из этих файлов и сборки отчёта выполните команды ниже.

```bash
python3 reports/lab5/profile.py
python3 reports/prepare_data.py --lab 5
python3 reports/build_reports.py --lab 5
```

Команда `python3 reports/lab5/profile.py --program "$build/lab5_odd_even"` перезапишет итоговый профиль после проверки бинарного ответа. Перед обновлением PDF сверьте численные выводы с новыми данными. Для Overleaf загрузите `overleaf.zip`, выберите компилятор XeLaTeX и главный документ `report.tex`.
