# Linear Regression - Normal Equation

## Introduction

In this article, we will discuss the normal equation in OLS linear regression. We will discuss the theory of the normal equation and the assumptions of OLS linear regression derived from the normal equation.

The normal equation in OLS linear regression is:

$$
\hat\beta = (X^T X)^{-1} X^T Y \tag{1}
$$

## Computing $(X^T X)^{-1}$

Let the input matrix $X$ have dimensions $m$ x $n$. $X^T$ will have dimensions $n$ x $m$. Therefore, $X^T X$ will be a square matrix with dimensions $n$ x $n$.

### Conditions for the invertibility of $X^T X$

If the input matrix $X$ has linearly dependent columns, then there exists no inverse for the matrix $X^T X$. We can prove this by showing that when matrix $X$ has linearly dependent columns, then the determinant of the matrix $X^T X$ is 0, which implies that the inverse of $X^T X$ does not exist.

{: .note-title }
> Inverse of a matrix
>
> The inverse of a matrix $A$ is,
>
> $$
> A^{-1} = \frac{adj(A)}{det(A)}
> $$
>
> Where, $adj(A)$ is the adjoint of $A$ and $det(A)$ is the determinant of $A$. From the equation, we can see that $det(A)=0$ makes the matrix $A^{-1}$ undefined.
>
> Matrix $A$ is invertible if the equation $Ax=b$ has a unique solution. Alternatively, $A$ is invertible if the equation $Ax=\vec0$ only has $x=\vec0$ as a solution, where $\vec0$ is the zero vector.

We denote row $i$ and column $j$ of $X$ as $X_{ij}$. Let $x_m$ be a column of $X$ that is linearly dependent on other columns of $X$, where $x_m = \sum_{j \ne m} k_j x_j$. Matrix multiplication for $X^T X$ gives us,

$$
(X^T X)_{ij} = x_i^T x_j
$$

We substitute $j=m$, and we get column $m$ of $X^T X$,

$$
\begin{align*}
(X^T X)_{im} &= x_i^T x_m \\
            &= x_i^T (\sum_{j\ne m} k_j x_j) \\
            &= \sum_{j\ne m} k_j (x_i^T x_j) \\
            &= \sum_{j\ne m} k_j (X^T X)_{ij}
\end{align*}
$$

We see that column m ($C_m$) of $X^T X$ is a linear combination of columns in $X^T X$. Therefore, applying the operation,

$$
C_m \leftarrow C_m - \sum_{j\ne m} k_j C_j
$$

Column $m$, $C_m$, becomes the zero vector. Having a zero vector in a matrix means the determinant is zero. Therefore, the inverse of $X^T X$ does not exist. This concludes the proof.

If $X$ has highly correlated columns (multicollinearity) and no linearly dependent columns, then the inverse $(X^T X)^{-1}$ exists, but the regression coefficients become unstable and sensitive to small changes in the data. Therefore, low correlation between the columns in $X$ is preferable. Dimension reduction algorithms such as PCA can help with multicolinearity by projecting the input space $X$ to a smaller subspace with uncorrelated columns.
