#include <cstdlib>
#include <iomanip>
#include <iostream>

int main() {
    int n;
    if (!(std::cin >> n) || n < 0) {
        return 0;
    }

    float* numbers = static_cast<float*>(std::malloc(static_cast<std::size_t>(n) * sizeof(float)));
    if (n > 0 && numbers == nullptr) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (!(std::cin >> numbers[i])) {
            std::free(numbers);
            return 0;
        }
    }

    for (int i = 0; i < n - 1; ++i) {
        for (int j = 0; j < n - i - 1; ++j) {
            if (numbers[j] > numbers[j + 1]) {
                float temp = numbers[j];
                numbers[j] = numbers[j + 1];
                numbers[j + 1] = temp;
            }
        }
    }

    std::cout << std::scientific << std::setprecision(6);
    for (int i = 0; i < n; ++i) {
        if (i > 0) {
            std::cout << ' ';
        }
        std::cout << numbers[i];
    }
    std::cout << '\n';

    std::free(numbers);
    return 0;
}
