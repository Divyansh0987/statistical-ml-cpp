# Linear Regression

## Introduction

This article focuses on Ordinary Least Squares (OLS) Linear Regression. More specifically, I will discuss the theory of OLS Linear Regression and my implemention in C++. I use the Eigen library for the linear algebra functions and optimisations.

Linear Regression takes the form:

$$
y=X\beta + \epsilon
\tag{1}
$$

Here, $y$ is a vector containing the output values, $X$ is the input matrix, and $\beta$ is a vector containing the regression coefficients. The goal of linear regression is to estimate the vector $\beta$ given the input matrix $X$ and the output vector $y$. $\epsilon$ is the error indepedent of $X$.

The estimate of the linear regression equation is written as,

$$
\hat y = X \hat \beta
$$

Where, the estimate of vector $\beta$ is denoted as $\hat\beta$, the estimate of $y$ is denoted as $\hat y$.

I will use this synthetic dataset to demonstrate linear regression:

$x_1$ | $x_2$ | $y$
:---: | :---: | :---:
1.09 | 0.92 | 1.03
2.05 | 4.45 | 1.87
3.04 | 8.88 | 2.91
4.16 | 16.56 | 3.83
5.09 | 25.10 | 5.04

***Table 1**: Data used for linear regression.*

## Defining the variables

We will first define the variables as shown below. Referring to table 1, the input matrix $X$ has 5 rows and 2 data columns. We include a column of ones in the input matrix for the intercept. Therefore, $X$ has dimensions 5 x 3, while the output vector $y$ has dimensions 5 x 1. Consequently, the vector $\beta$ has dimensions 3 x 1. We represent $\beta$ by the variable $b$.

{% raw %}

```cpp
MatrixXd x {{1.0, 1.09, 0.92}, {1.0, 2.05, 4.45}, {1.0, 3.04, 8.88}, {1.0, 4.16, 16.56}, {1.0, 5.09, 25.1}};
VectorXd y {{1.03, 1.87, 2.91, 3.83, 5.04}};
VectorXd b = VectorXd::Random(x.cols());
```

{% endraw %}

## Loss Function

The loss function measures how much the model's predicted outputs differ from the observed outputs. In OLS, we construct the loss function using the Mean Squared Error (MSE):

$$
\begin{align*}
L(\hat\beta) &= \frac{\sum_{i=1}^n (y_i - \hat y_i)^2}{n} \\
            &= \frac{(Y-\hat Y)^T(Y-\hat Y)}{n} \\
            &= \frac{(Y-X\hat\beta)^T(Y-X\hat\beta)}{n} \tag{2}
\end{align*}
$$

The second and the third equations are the MSE in linear algebra notation, which we will be using moving forward. Here, $Y$ is the output vector from the dataset, $\hat Y$ is the estimate of the output vector, the difference $Y-X\hat\beta$ is the residual, and n is the number of data points.

We can calculate the residual as given below.

{% raw %}

```cpp
VectorXd calculate_residual(const MatrixXd& x, const VectorXd& y, const VectorXd& b) {
    return y - x*b;
}
```

{% endraw %}

Using the residual, we can calculate the loss using the function below.

{% raw %}

```cpp
double calculate_loss(const VectorXd& residual) {
    return residual.squaredNorm() / residual.size();
}
```

{% endraw %}

## Minimising the Loss Function

The best estimate of the regression equation occurs when the loss function is minimised. The loss function can be minimised using different approaches. In this article, we introduce and derive the Normal Equation and explore Gradient Descent as a method for implementing linear regression.

### Normal Equation Derivation

The loss function is minimised when the gradient of the loss function with respect to the regression coefficient $\hat\beta$ ($\nabla_{\hat\beta}{L}$) equals 0.

{: .note }
The product rule for vector functions is $\nabla_{x} (u^Tv) = (\frac{\partial u}{\partial x})^T v + (\frac{\partial v}{\partial x})^T u$.

$$
\begin{align*}
\nabla_{\hat\beta}{L} &= \frac{(-X)^T(Y-X\hat\beta) + (-X)^T(Y-X\hat\beta)}{n} \\
                    &= \frac{-2X^T(Y-X\hat\beta)}{n} \tag{3}
\end{align*}
$$

Equating the gradient to 0 and solving for $\hat\beta$ gives,

$$
\hat\beta = (X^T X)^{-1} X^T Y
\tag{4}
$$

### Gradient Descent

Gradient descent involves iterating the value of $\hat\beta$ until we reach the minimum of the loss function. We define $\eta$ as the learning rate, which can be thought of as the degree of effect of the gradient on $\hat\beta$ at every iteration. Thus, we iterate $\hat\beta$ as follows:

$$
\hat\beta_2 = \hat\beta_1 - \nabla_{\hat\beta}{L}*\eta \tag{5}
$$

The implementation of gradient descent is given below. We have two conditions for ending the gradient descent. The first condition is the number of iterations, which we set as 100,000. The second condition is the gradient tolerance, which represents how far the gradient can be from 0 to stop. We also calculate the residual once before the loop to ensure the residual has a valid value at the first iteration.

{% raw %}

```cpp
VectorXd residual = calculate_residual(x, y, b);
VectorXd grad;
const double learning_rate = 0.0005;
const double grad_tol = 1e-12;
const int num_iter = 100000;

for (int i = 0; i < num_iter; i++) {
    grad = (-2.0 / y.size()) * x.transpose() * residual;
    if (grad.norm() < grad_tol) {
        break;
    }
    b = b - grad * learning_rate;
    residual = calculate_residual(x, y, b);
}
```

{% endraw %}

## Metrics

At the end of the loop, we calculate the loss and the $R^2$ value. We also output the estimated values of $\hat\beta$. $R^2$ is the coefficient of determination and it explains the proportion of variation in $y$ explained by the regression model. The formula for the $R^2$ value is:

$$
\begin{align*}
R^2 &= 1 - \frac{SSE}{TSS} \\
    &= 1 - \frac{\sum_{i=1}^{n} (y_i - \hat y_i)^2}{\sum_{i=1}^{n} (y_i - \bar y)^2} \tag{6}
\end{align*}
$$

Where SSE is the sum of squared errors and TSS is the total sum of squares.

{% raw %}

```cpp
double loss = calculate_loss(residual);
double y_mean = y.mean();
double sum_of_squared_errors = loss * y.size();
double total_sum_of_squares = (y.array() - y_mean).matrix().dot((y.array() - y_mean).matrix());

cout << "Loss: " << loss << endl;
cout << "Coefficients: \n" << b << endl;
cout << "R-squared: " << 1 - sum_of_squared_errors / total_sum_of_squares << endl;
```

{% endraw %}

Running the code gives the following output:

```txt
Loss: 0.00568932
Coefficients:
0.227156
0.71395
0.0452696
R-squared: 0.997154
```

The y-intercept of the regression equation is 0.227156, while the coefficients for both input columns are 0.71395 and 0.0452696.

## Experimenting with Gradient Descent

We can test values of the learning rate, $\eta$, to see the behaviour of the gradient descent.

![Convergence Plot](../plots/lr_loss_curve-converging.png)

***Figure 1**: Converging MSE Loss at $\eta=0.001, 0.0001$ and $0.0005$.*

Zooming in more, we can see that $\eta = 0.0001$ does not converge at the minimum, while $\eta = 0.001$ and $\eta = 0.0005$ converge at the minimum loss.

![Convergence Plot Zoom In](../plots/lr_loss_curve-converging-zoomin.png)

***Figure 2**: Zoom in of the converging MSE Loss at $\eta=0.001, 0.0001$ and $0.0005$.*

For $\eta = 0.005$ and $\eta = 0.01$, the MSE loss diverge to infinity.

![Divergence Plot](../plots/lr_loss_curve-diverging.png)

***Figure 3**: Diverging MSE Loss at $\eta=0.005$ and $0.01$.*
