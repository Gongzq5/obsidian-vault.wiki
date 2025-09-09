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

<img width="992" height="612" alt="image" src="https://github.com/user-attachments/assets/20b8f598-ec31-4c7b-9063-ffbf4d1ff496" />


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

## GQA：分组，几个头公用 K 和 V

GQA 比 MQA 进一步，分成了几个组，避免 K/V 太少。

<img width="1714" height="670" alt="image" src="https://github.com/user-attachments/assets/6d2ca594-ad90-411c-b5b2-a485294b7183" />

## MLA: 

[^1]: https://docs.google.com/document/d/105Cw-oZsxSc-lc8LnepI1FlC5h87Fdhrwd899mRGuYo/edit?tab=t.0
[^2]: https://zhuanlan.zhihu.com/p/19663561530
[^3]: https://zhuanlan.zhihu.com/p/686149289