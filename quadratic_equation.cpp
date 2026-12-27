#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    float a, b, c;
    if (!(std::cin >> a >> b >> c)) {
        return 0;
    }

    std::cout << std::fixed << std::setprecision(6);

    if (a == 0.0f) {
        if (b != 0.0f) {
            std::cout << -c / b;
        } else if (c == 0.0f) {
            std::cout << "any";
        } else {
            std::cout << "incorrect";
        }
    } else {
        float discriminant = b * b - 4.0f * a * c;
        if (discriminant > 0.0f) {
            float square_root = std::sqrt(discriminant);
            std::cout << (-b + square_root) / (2.0f * a) << ' '
                      << (-b - square_root) / (2.0f * a);
        } else if (discriminant == 0.0f) {
            std::cout << -b / (2.0f * a);
        } else {
            std::cout << "imaginary";
        }
    }

    std::cout << '\n';
    return 0;
}
