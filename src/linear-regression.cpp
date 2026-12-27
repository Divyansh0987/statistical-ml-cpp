#include <iostream>
#include <Eigen/Dense>
#include <fstream>

using namespace std;
using Eigen::MatrixXd;
using Eigen::VectorXd;
ofstream file("data/lr-loss-0.01.csv");

VectorXd calculate_residual(const MatrixXd& x, const VectorXd& y, const VectorXd& b) {
    return y - x*b;
}

double calculate_loss(const VectorXd& residual) {
    return residual.squaredNorm() / residual.size();
}

int main() {
    MatrixXd x {{1.0, 1.09, 0.92}, {1.0, 2.05, 4.45}, {1.0, 3.04, 8.88}, {1.0, 4.16, 16.56}, {1.0, 5.09, 25.10}};
    VectorXd y {{1.03, 1.87, 2.91, 3.83, 5.04}};
    VectorXd b = VectorXd::Random(x.cols());

    VectorXd residual = calculate_residual(x, y, b);
    VectorXd grad;

    double loss;
    const double learning_rate = 0.01;
    const double grad_tol = 1e-12;
    const int num_iter = 100000;

    file << "iteration,loss\n";

    for (int i = 0; i < num_iter; i++) {
        grad = (-2.0 / y.size()) * x.transpose() * residual;

        loss = calculate_loss(residual);
        file << i << "," << loss << "\n";

        if (grad.norm() < grad_tol) {
            break;
        }
        b = b - grad * learning_rate;
        residual = calculate_residual(x, y, b);
    }
    file.close();

    loss = calculate_loss(residual);
    double y_mean = y.mean();
    double sum_of_squared_errors = loss * y.size();
    double total_sum_of_squares = (y.array() - y_mean).matrix().dot((y.array() - y_mean).matrix());

    cout << "Loss: " << loss << endl;
    cout << "Coefficients: \n" << b << endl;
    cout << "R-squared: " << 1 - sum_of_squared_errors / total_sum_of_squares << endl;

    return 0;
}