# Attention

抽象了 3 个向量，分别称为 $q, k, v$，这里借鉴了数据库的概念。
如何形象的理解呢，

* $q$：表示一个查询，编码了“当前这个 token 更关注哪些信息”
* $k$：表示一个关键字，编码了“当前这个 token 可以提供哪些信息”
* $v$：表示一个含义，编码了“当前这个 token 自己拥有哪些信息”

这样，对于每个词，就可以使用自己的 $q$，去和前边每个词的 $k$ 去匹配，就可以查到自己更关注哪个 token：谁可以给我更关心的信息，谁对我更重要？然后去每个 token 的 $v$ 里，根据不同 token 的重要性，将他们的 $v$ 加权求和，得到自己当前关心的表示。

最终抽象得到的公式就是

$$
h = softmax(\frac{QK^T}{\sqrt{d}}) V
$$

输入维度是多少呢？`(batch_size, seq_len, d_model)`

## MHA (Multi-Head-Attention)

多头注意力。

我们上面谈到的一个 QKV 作为一个头，MHA 就是有多组不同的 QKV，使得 QKV 可以捕捉到语义信息里不同的部分。[^1]

![](https://github.com/user-attachments/assets/20b8f598-ec31-4c7b-9063-ffbf4d1ff496)

计算一下，MHA 对一个 TOKEN，需要保存多少的 kvcache 呢？

```
KV size = 2 \
          * l（模型层数）\
          * n_h（每层head数量）\
          * d_h（单个head的维度）
```

# KV 缓存压缩方案

> 这个文章[^2]里提供了几个流派，我们后边会接触到主要会包括
> 
> * 信息共享派：即改变多头机制中 Q, K, V 的一一对应关系，而采用 Q 与 KV 多对一的方式以共享 KV，这也是当前主流预训练模型所采用的方式, 典型方案如 GQA, MQA
> * 分解映射派：即在 attention 机制的计算框架下，通过低秩分解、因子分解等方法仅保留少量的缓存信息，然后通过计算（近似）等价变换为 KV , 典型方案如 [MLA](https://arxiv.org/abs/2405.04434), [TPA](https://arxiv.org/abs/2501.06425), [MFA](https://arxiv.org/abs/2412.19255)，本篇将主要讨论该方法
> * 线性改造派：即部分或完全放弃 softmax attention, 而将 attention 机制进行线性化处理，以使缓存量不随序列长度增加而显著增加，典型方案如 RWKV, RetNet, Mamba, MiniMax-01

还有一个比较好的文章是：https://zhuanlan.zhihu.com/p/686149289[^3]

## MQA：多个头共用 K 和 V

标准 MHA 是，生成一个维度为 `d_model=512` 的 hidden state，然后进行切分，将 hidden state `d_head=64` 送到每个头作为输入。
进化到 MQA，我们的 K 和 V 的维度就变化了，变成了 `d_model=d_head=64`，i.e. `W_k [ 512x512 => 512x64 ]`。

这样的话，多个头就只有 Q 不同了，Q 的维度还是 512，需要按照不同的头进行切分。

```
对于 MQA

KV size = 2 \
          * l（模型层数）\
          * d_h（单个head的维度）
```

## GQA：分组，几个头公用 K 和 V

GQA 比 MQA 进一步，分成了几个组，避免 K/V 太少。

![](https://github.com/user-attachments/assets/6d2ca594-ad90-411c-b5b2-a485294b7183)

```
对于 GQA 

KV size = 2 \
          * l（模型层数）\
          * d_h（单个head的维度）\
          * group_num（分组的数量）
```

## MLA: 

> 我们通过 https://zhuanlan.zhihu.com/p/16730036197 来学习一下 MLA

对于

* Q：
  1. 将 $h_t$ 压缩到一个 latent 向量， $c_t^Q = W^{DQ}h_t$
  2. 后续计算的时候再还原到原本的大小， $[q_{t,1}^C, ...] = q_t^C = W^{UQ}c_t^Q$
  3. 计算rope部分，对压缩的结果应用 rope 变换，Q 就是 $[q_{t,1}^R, ...] = q_t^R = RoPE(W^{QR}c_t^Q)$
  4. 然后把 2和3 得到的 C 部分和 Rope 部分 concat 到一起，得到 $q_{t,i}=[q_{t,i}^C; q_{t,i}^R]$
* K 和 V: 
  1. 将 $h_t$ 压缩到一个 latent 向量 $c_t^{KV}$ （注意：kv用同一个）
  2. 然后用一个上投影矩阵分别还原到原本的大小 $k_t^c, v_t^c$
  3. 计算 rope 部分，对 k 来应用 rope 变换，k 就得到了 $k_t^R = RoPE(W^{KR}h_t)$
  4. 然后把 2和3 得到的 C 部分和 Rope 部分 concat 到一起，得到 $k_{t,i}=[k_{t,i}^C; k_{t,i}^R]$，v 就正常处理

> 这里 kv 有些细节是，k 的 rope 计算，直接从 $h_t$ 得到的结果，所以是个类似 MQA 的计算，所有头共享一个 k 的 rope 部分

最后将 QKV 结合起来，

$$
QK^T = [q_{t,i}^C; q_{t,i}^R] \times [k_{t,i}^C; k_{t,i}^R]^T = q_{t,i}^Ck_{t,i}^C + q_{t,i}^Rk_{t,i}^R
$$

可以看到，刚好抽出来了一个 Rope 的部分单独乘积计算结果

```
对于 MLA

KV size = (c_k^{KV} + k_t^R) * l（模型层数）\
        = (d_c + k_r) * l \
( 这里，deepseek 的选择是，d_c = 4 * d_h，k_r = d_h / 2 )
        = 4.5 * d_h * l
```

## DSA (Deepseek Sparse Attention)

![](https://github.com/user-attachments/assets/041764ec-53a8-4cde-95c5-daed1d953e84)

DSA 的基本思路是，

1. 粗筛：使用了一个多头的 indexer，可以快速的计算出当前 token 和过往历史中哪些 token 更相关。
2. 精排：计算出这个结果以后，Attention 就只需要计算粗筛后那些历史 token 就可以了。

公式可以看一下

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^{I} \cdot ReLU(q_{t,j}^I \cdot k_s^I)
$$

其中，
- $H^I$ 表示了 indexer 有多少个头
- $q, w$ 都是直接从 $h_t$ 就可以算出来的
- $k_s^I$ 是过往的 token 的 key

形象化的理解一下，$w$ 就是 indexer 的每个头对于当前这个 token 的重要程度。

[^1]: https://docs.google.com/document/d/105Cw-oZsxSc-lc8LnepI1FlC5h87Fdhrwd899mRGuYo/edit?tab=t.0
[^2]: https://zhuanlan.zhihu.com/p/19663561530
[^3]: https://zhuanlan.zhihu.com/p/686149289