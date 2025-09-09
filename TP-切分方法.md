解决矩阵乘法的分布式乘

## 先来复习一下矩阵乘法

向量乘法主要包括点乘（标量乘法）和叉乘（向量乘法）。

### 内积

$$
\mathbf{a} \cdot \mathbf{b} = a_1 b_1 + a_2 b_2 + \dots + a_n b_n = \sum_{i=1}^n a_i b_i
$$

### 矩阵乘

$$
c_{ik} = \sum_{j=1}^n a_{ij} b_{jk}
$$

其中，矩阵 $\mathbf{A}$ 的第 $i$ 行与矩阵 $\mathbf{B}$ 的第 $k$ 列逐元素相乘后求和，得到 $\mathbf{C}$ 的第 $(i,k)$ 个元素。

![](Pasted%20image%2020250823143100.png)

## RowParallelLinear 行切参数矩阵（对应列切输入矩阵）

$$
Y = XA
$$

进行一下形状的分析 `X = [ h, h ], A = [ h, h] `

$$
X=[X_1, X_2], A=\left[\begin{array}{c} A_1 \\ A_2 \end{array}\right]
$$

拆分后的形状是：`X_1/2 = [ h, h/2 ], A_1/2 = [ h/2, h ]`

$$
Y = XA=[X_1, X_2] \cdot \left[\begin{array}{c} A_1 \\ A_2 \end{array}\right] = [X_1\cdot A_1 + X_2\cdot A_2]
$$

矩阵乘的每个项是：`X_1 * A_1 = X_2 * A_2 = [ h, h ]`。
这个 size 是正确的，但是每个项呢，都少加了一半的行/列的乘积（就是每一项都是 X 一半的列，乘以 A 一半的行），需要加另一半的结果。
比如说本来 $c_{i,j} = \sum_{k=0}^{max}{X_{i,k}\cdot A_{k,j}} = X_{0,0}A_{0,0} + X_{0,1}A_{1,0} + X_{0,2}A_{2,0} + ...$ ，结果现在只加了一半，另一半在另一个机器上，所以需要 `all_reduce`

所以，在此时，那么需要将 $X_1, A_1$ 放到 `device 0` 上，然后 $X_2, A_2$ 放到 `device 1` 上，分别进行计算，计算结果需要加在一起，那么只需要一个 `all_reduce(sum)` 即可。

`all_reduce` 的结果可以参考[集合通信](集合通信.md)，是每个进程都一起发起 reduce 操作（ a_on_device0 + a_on_device1），所以结果是，每个进程都有完全相同的结果。

## ColumnParallelLinear 列切参数矩阵（对应：行切输入矩阵）

$$
Y = XA
$$
$$
A=[A_1, A_2]
$$

我们假装拆分了 X 来标识 

$$
X=\left[\begin{array}{c} X_1 \\ X_2 \end{array}\right], A=[A_1, A_2]
$$

$$
Y = XA = \left[\begin{array}{c} X_1 \\ X_2 \end{array}\right] \cdot [A_1, A_2] = \left[\begin{array}{cc} X_1A_1 && X_1A_2 \\ X_2A_1 && X_2A_2 \end{array}\right] = [X\cdot A_1, X\cdot A_2]
$$

再来算算形状，`X = [a, h], A = [h, b]`，`A_1/2 = [h, b/2]`，所以 `X*A_1 = X*A_2 = [a, b/2]`，Y 刚好是 `[ a, b ]`。

如果真的来切 X，那么会发现每个有 $A_1$ 的卡都需要 $X_1, X_2$ 两个部分，这意味着还需要额外的在卡间交换 X1/X2 的信息，所以标准实现里不会切分 X

所以，在此时，可以将 $A_1$ 放到 `device 0` 上，然后 $A_2$ 放到 `device 1` 上，分别进行计算，计算结果是通过 `all_gather` 采集到一起即可。

## Col -> Row 的结合

Col 后，每个卡上都有一部分完整的结果，因此可以不 `all_gather`，直接进行下一步的计算。

比如得到了新矩阵的

```
 [   X * A1,     X * A2 ]
	device0      device1
```

这个作为下一个计算的 X，刚好和 Row 的列切 X 方式是一致的（what a coincidence！）
再经过一次 RowLinear，刚好可以得到一个需要 `AllReduce` 的完整结果。
