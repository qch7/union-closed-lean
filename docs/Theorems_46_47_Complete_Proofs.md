# 定理 46 与定理 47 完整严格证明

> **日期**：2026-12-02  
> **所属课题**：Frankl 并闭集猜想（Union-Closed Sets Conjecture, 1979）— Checkpoint 19 无条件全维度新世界纪录 $\max_{1\le i\le n} p_i \ge 0.383180000$  
> **对应验证代码**：`verification/verify_cp19_part2_all_N.py`

---

## 0. 公共记号与设定

设 $\mathcal{F} \subseteq \{0,1\}^n$ 为有限并闭集族（$|\mathcal{F}| \ge 2$），令 $A = (A_1,\dots,A_n) \sim \mathrm{Unif}(\mathcal{F})$。对任意子集 $S \subseteq [n]$，记集合函数
$$f(S) := H(A_S), \qquad f(j \mid S) := f(S \cup \{j\}) - f(S) = H(A_j \mid A_S).$$
由 Shannon 熵的基本性质，$f$ 满足：
1. **归一化**：$f(\emptyset) = 0$；
2. **单调性**：对一切 $S \subseteq U \subseteq [n]$，有 $f(U) \ge f(S)$；
3. **次模性**（条件化降熵）：对一切 $S' \subseteq S \subseteq [n]$ 与 $j \in [n]$，有 $f(j \mid S) \le f(j \mid S')$。

给定阈值 $\delta > 0$，按**阈值贪心算法**构造活跃宇宙 $T = \{j_1,\dots,j_N\} \subseteq [n]$：
- 令 $T_0 := \emptyset$；
- 对 $s = 0,1,\dots$，只要 $\max_{j \notin T_s} f(j \mid T_s) > \delta$，便任选
  $$j_{s+1} \in \arg\max_{j \notin T_s} f(j \mid T_s), \qquad T_{s+1} := T_s \cup \{j_{s+1}\};$$
- 当首次出现 $\max_{j \notin T_N} f(j \mid T_N) \le \delta$ 时停止，令 $T := T_N$，$\bar T := [n] \setminus T$。

假设 $N := |T| \ge 1$，记：
- **活跃宇宙均熵**：$\bar h := \frac{1}{N} H(A_T) = \frac{1}{N} f(T)$；
- **余项归一化熵**：$B := \frac{1}{N} H(A_{\bar T} \mid A_T) \ge 0$；
- **均匀随机排列逐位条件熵均值**：取 $\pi_T \sim \mathrm{Unif}(S_T)$，记 $\pi_T(\le j) := \{\pi_T(1),\dots,\pi_T(j)\}$（约定 $\pi_T(\le 0) = \emptyset$），令
  $$h_j := \mathbb{E}_{\pi_T \sim \mathrm{Unif}(S_T)}\!\left[ H\!\big(A_{\pi_T(j+1)} \mid A_{\pi_T(\le j)}\big) \right], \qquad j = 0, 1, \dots, N-1.$$
  由熵链式法则立得 $\frac{1}{N}\sum_{j=0}^{N-1} h_j = \frac{1}{N} H(A_T) = \bar h$，且由次模性有 $h_0 \ge h_1 \ge \dots \ge h_{N-1} \ge 0$。

---

## 1. 定理 46（随机子集 Bernoulli–NWF 贪心定理）

### 定理陈述
对一切有限正整数 $N \ge 1$，以及一切整数 $m \in \{1,\dots,N\}$ 与 $k \in \{0,1,\dots,N\}$，均有精确不等式（无任何渐近误差）：
$$\bar h \;\ge\; \left(1 - \left(1 - \frac{k}{N}\right)^{N/m}\right)\frac{1}{N}\sum_{j=0}^{m-1} h_j \;+\; \left(1 - \frac{k}{N}\right)\delta.$$

### 完整证明

固定 $m \in \{1,\dots,N\}$ 与 $k \in \{0,1,\dots,N\}$。令 $R_m$ 为 $T$ 中均匀随机选取的 $m$ 元子集（即 $R_m \sim \mathrm{Unif}\binom{T}{m}$），记
$$F_m := \mathbb{E}_{R_m}\big[f(R_m)\big].$$

**第 1 步：将 $F_m$ 写作前 $m$ 步熵之和。**  
取 $\pi_T \sim \mathrm{Unif}(S_T)$，则前 $m$ 个元素构成的集合 $\{\pi_T(1),\dots,\pi_T(m)\}$ 与 $R_m$ 同分布。按链式法则裂项并取期望得：
$$F_m = \mathbb{E}_{\pi_T}\!\left[\sum_{j=0}^{m-1} H\!\big(A_{\pi_T(j+1)} \mid A_{\pi_T(\le j)}\big)\right] = \sum_{j=0}^{m-1} h_j \;\ge\; 0.$$

**第 2 步：对每一步贪心 $T_s \to T_{s+1}$ 建立随机子集收缩不等式。**  
对任意 $s \in \{0,1,\dots,k-1\}$ 和任意 $m$ 元子集 $R_m \subseteq T$，先由单调性，再将 $R_m \setminus T_s = \{x_1,\dots,x_r\}$ 逐元展开并利用次模性：
$$f(R_m) - f(T_s) \;\le\; f(R_m \cup T_s) - f(T_s) = \sum_{\ell=1}^{r} f\!\big(x_\ell \mid T_s \cup \{x_1,\dots,x_{\ell-1}\}\big) \;\le\; \sum_{x \in R_m \setminus T_s} f(x \mid T_s).$$
因为 $R_m \setminus T_s \subseteq T \setminus T_s \subseteq [n] \setminus T_s$，由贪心步 $j_{s+1} \in \arg\max_{j \notin T_s} f(j \mid T_s)$ 的极大性，对每个 $x \in R_m \setminus T_s$ 都有
$$f(x \mid T_s) \;\le\; f(j_{s+1} \mid T_s) = f(T_{s+1}) - f(T_s).$$
因此
$$f(R_m) - f(T_s) \;\le\; |R_m \setminus T_s| \cdot \big(f(T_{s+1}) - f(T_s)\big).$$
对 $R_m \sim \mathrm{Unif}\binom{T}{m}$ 取期望。由于 $|T \setminus T_s| = N - s$ 且每个元素 $x \in T \setminus T_s$ 落入 $R_m$ 的概率均为 $\mathbb{P}(x \in R_m) = \frac{m}{N}$，由期望线性性得
$$\mathbb{E}\big[|R_m \setminus T_s|\big] = \sum_{x \in T \setminus T_s} \frac{m}{N} = \frac{m(N-s)}{N}.$$
代回上式并移项，得到对一切 $s \in \{0,1,\dots,k-1\}$：
$$f(T_{s+1}) - f(T_s) \;\ge\; \frac{N}{m(N-s)}\big(F_m - f(T_s)\big),$$
等价于
$$F_m - f(T_{s+1}) \;\le\; \left(1 - \frac{N}{m(N-s)}\right)\big(F_m - f(T_s)\big). \tag{1}$$

**第 3 步：证明 $f(T_k) \ge \left(1 - \left(1 - \frac{k}{N}\right)^{N/m}\right) F_m$（严格处理正负号情形）。**  
- 若 $k = 0$，右边为 $0 = f(\emptyset)$，显然成立。
- 设 $k \ge 1$，分两种情形讨论：
  - **情形 A：$f(T_k) \ge F_m$。**  
    因为 $F_m \ge 0$ 且 $\left(1 - \frac{k}{N}\right)^{N/m} \in [0,1]$，直接有
    $$f(T_k) \;\ge\; F_m \;\ge\; \left(1 - \left(1 - \frac{k}{N}\right)^{N/m}\right) F_m.$$
  - **情形 B：$f(T_k) < F_m$。**  
    由 $f$ 的单调性，$0 = f(T_0) \le f(T_1) \le \dots \le f(T_k) < F_m$，故对一切 $s \in \{0,1,\dots,k\}$ 皆有
    $$F_m - f(T_s) > 0.$$
    特别地，在 (1) 式中左边 $F_m - f(T_{s+1}) > 0$ 且右边 $F_m - f(T_s) > 0$，这强制保证对一切 $s \in \{0,1,\dots,k-1\}$ 必有
    $$1 - \frac{N}{m(N-s)} > 0.$$
    此时令 $r := \frac{N}{m} \ge 1$，并取 $u_s := -\frac{1}{N-s} \in [-1, 0)$（由于 $s \le k-1 \le N-1$，必有 $N-s \ge 1$，故 $u_s \ge -1$）。考虑辅助函数 $\phi(u) := (1+u)^r - (1 + ru)$（$u \ge -1$）：其导数 $\phi'(u) = r\big((1+u)^{r-1} - 1\big)$ 在 $u \in [-1,0]$ 上非正，故 $\phi(u) \ge \phi(0) = 0$，即**广义 Bernoulli 不等式** $(1+u)^r \ge 1 + ru$ 成立。代入 $u = u_s$ 得
    $$0 \;<\; 1 - \frac{N}{m(N-s)} \;\le\; \left(1 - \frac{1}{N-s}\right)^{N/m} = \left(\frac{N-s-1}{N-s}\right)^{N/m}. \tag{2}$$
    因 (1) 式与 (2) 式中各项因子全部严格为正，将 $s = 0,1,\dots,k-1$ 逐项连乘并相消（利用 $f(T_0) = 0$）：
    $$F_m - f(T_k) \;\le\; \left[\prod_{s=0}^{k-1} \left(1 - \frac{N}{m(N-s)}\right)\right](F_m - f(T_0)) \;\le\; \left[\prod_{s=0}^{k-1}\left(\frac{N-s-1}{N-s}\right)^{N/m}\right] F_m = \left(\frac{N-k}{N}\right)^{N/m} F_m.$$
    移项即得
    $$f(T_k) \;\ge\; \left(1 - \left(1 - \frac{k}{N}\right)^{N/m}\right) F_m. \tag{3}$$

**第 4 步：补上后 $N - k$ 步阈值增量并归一化。**  
由贪心算法停止条件，对每个 $s \in \{k, k+1, \dots, N-1\}$ 都有 $f(T_{s+1}) - f(T_s) = f(j_{s+1} \mid T_s) > \delta$。求和得
$$f(T) - f(T_k) = \sum_{s=k}^{N-1} \big(f(T_{s+1}) - f(T_s)\big) \;\ge\; (N - k)\delta.$$
将其与 (3) 式相加，并两边同除以 $N$（代回 $\bar h = \frac{1}{N} f(T)$ 与 $F_m = \sum_{j=0}^{m-1} h_j$）：
$$\bar h \;\ge\; \left(1 - \left(1 - \frac{k}{N}\right)^{N/m}\right)\frac{1}{N}\sum_{j=0}^{m-1} h_j \;+\; \left(1 - \frac{k}{N}\right)\delta. \qquad \square$$

---

## 2. 定理 47（均匀排列纤维条件化对偶）

### 记号与定理陈述
记 $c_{42} = 0.382885259$ 为 Stage 0（`verification/certify_thm42_fast.py`）已严格认证的熵版定理 42 常数，即对**任意**非空有限并闭族 $\mathcal{G} \subseteq \{0,1\}^d$、$Y \sim \mathrm{Unif}(\mathcal{G})$ 以及**任意**坐标排列 $\tau \in S_d$，恒有
$$\sum_{\ell=1}^{d} \mathbb{P}[Y_{\tau(\ell)} = 1]\, H\!\big(Y_{\tau(\ell)} \mid Y_{\tau(<\ell)}\big) \;\ge\; c_{42}\, H(Y). \tag{Thm 42}$$
（注：当 $|\mathcal{G}| = 1$ 时两侧皆为 $0$，上式平凡成立。）

对任意 $k \in \{0,1,\dots,N-1\}$ 与固定排列 $\pi_T \in S_T$，记第 $k+1$ 步条件边际随机变量为
$$X_{\pi_T, k} := \mathbb{P}\!\big[A_{\pi_T(k+1)} = 1 \mid A_{\pi_T(\le k)}\big] \in [0,1],$$
其分布记为 $\mu_{\pi_T, k}$。对任意截断阈值 $t_0 \in (0, c_{42})$，定义
$$q_k := \mathbb{E}_{\pi_T \sim \mathrm{Unif}(S_T)}\!\left[\int_0^1 (x - t_0)_+\, h(x)\, d\mu_{\pi_T, k}(x)\right] = \mathbb{E}_{\pi_T \sim \mathrm{Unif}(S_T)}\!\Big[\mathbb{E}_{A_{\pi_T(\le k)}}\!\big[(X_{\pi_T, k} - t_0)_+\, h(X_{\pi_T, k})\big]\Big],$$
其中 $(u)_+ := \max(u, 0)$。

**定理 47**：对一切 $k \in \{0,1,\dots,N-1\}$ 与一切 $t_0 \in (0, c_{42})$，成立
$$q_k \;\ge\; \frac{c_{42} - t_0}{N - k}\sum_{j=k}^{N-1} h_j \;-\; (1 - c_{42})\frac{N}{N - k}\, B.$$

### 完整证明

固定 $k \in \{0,1,\dots,N-1\}$、固定任意排列 $\pi_T \in S_T$，并任取 $\bar T$ 的一个固定排列 $\sigma_{\bar T}$。记前缀坐标集 $S := \pi_T(\le k) = \{\pi_T(1),\dots,\pi_T(k)\}$。

**第 1 步：验证每个前缀纤维都是并闭集族且条件分布均匀。**  
对任意前缀取值 $a \in \mathrm{supp}(A_S) \subseteq \{0,1\}^k$，定义纤维
$$\mathcal{F}_a := \big\{ y \in \{0,1\}^{[n]\setminus S} : (a, y) \in \mathcal{F} \big\}.$$
若 $y, y' \in \mathcal{F}_a$，则 $(a, y), (a, y') \in \mathcal{F}$；由 $\mathcal{F}$ 并闭知 $(a \vee a,\, y \vee y') = (a,\, y \vee y') \in \mathcal{F}$，故 $y \vee y' \in \mathcal{F}_a$。因此 $\mathcal{F}_a$ 是非空有限并闭集族。又因 $A \sim \mathrm{Unif}(\mathcal{F})$，条件随机向量 $Y^{(a)} := \big(A_{[n]\setminus S} \mid A_S = a\big)$ 恰服从 $\mathrm{Unif}(\mathcal{F}_a)$。

**第 2 步：在纤维 $\mathcal{F}_a$ 上沿后缀排列施加熵版定理 42。**  
将剩余坐标集 $[n] \setminus S = (T \setminus S) \sqcup \bar T$ 按如下顺序 $\tau$ 排列：先排 $T \setminus S$ 中的 $\pi_T(k+1), \pi_T(k+2), \dots, \pi_T(N)$，再按 $\sigma_{\bar T}$ 排 $\bar T$ 中的所有坐标。

对任意 $u \in [n] \setminus S$，记纤维边际为
$$p_u(a) := \mathbb{P}[A_u = 1 \mid A_S = a] \in [0,1];$$
对 $r \in \{k+1,\dots,N\}$，记纤维内逐位条件熵为
$$H_{\pi_T, r}(a) := H\!\big(A_{\pi_T(r)} \mid A_S = a,\; A_{\pi_T(k+1)},\dots,A_{\pi_T(r-1)}\big).$$
对 $Y^{(a)} \sim \mathrm{Unif}(\mathcal{F}_a)$ 与排列 $\tau$ 应用 (Thm 42)：
$$\sum_{r=k+1}^{N} p_{\pi_T(r)}(a)\, H_{\pi_T, r}(a) \;+\; \sum_{i \in \bar T} p_i(a)\, H\!\big(A_i \mid A_S = a,\; A_{T\setminus S},\; A_{\bar T_{<i}}\big) \;\ge\; c_{42}\, H\!\big(A_{[n]\setminus S} \mid A_S = a\big).$$
注意到：
- 对每个 $i \in \bar T$ 均有 $p_i(a) \le 1$，故由链式法则，左边第二项不超过 $H(A_{\bar T} \mid A_S = a, A_{T\setminus S})$；
- 右边由链式法则精确分解为 $H(A_{[n]\setminus S} \mid A_S = a) = \sum_{r=k+1}^N H_{\pi_T, r}(a) + H(A_{\bar T} \mid A_S = a, A_{T\setminus S})$。

代入并两边同时减去 $t_0 \sum_{r=k+1}^N H_{\pi_T, r}(a) + H(A_{\bar T} \mid A_S = a, A_{T\setminus S})$，得
$$\sum_{r=k+1}^{N} \big(p_{\pi_T(r)}(a) - t_0\big)\, H_{\pi_T, r}(a) \;\ge\; (c_{42} - t_0)\sum_{r=k+1}^{N} H_{\pi_T, r}(a) \;-\; (1 - c_{42})\, H\!\big(A_{\bar T} \mid A_S = a, A_{T\setminus S}\big). \tag{4}$$

**第 3 步：正部截断 + 条件化降熵消去后缀依赖。**  
对每个 $r \in \{k+1,\dots,N\}$，先用 $H_{\pi_T, r}(a) \ge 0$ 与 $p_{\pi_T(r)}(a) - t_0 \le \big(p_{\pi_T(r)}(a) - t_0\big)_+$，再由于 $\big(p_{\pi_T(r)}(a) - t_0\big)_+ \ge 0$ 且**条件化降熵**给出
$$H_{\pi_T, r}(a) = H\!\big(A_{\pi_T(r)} \mid A_S = a,\; A_{\pi_T(k+1)},\dots,A_{\pi_T(r-1)}\big) \;\le\; H\!\big(A_{\pi_T(r)} \mid A_S = a\big) = h\!\big(p_{\pi_T(r)}(a)\big).$$
由于正部截断 $(\cdot)_+$ 保证系数非负，乘以上界保持不等号方向：
$$\big(p_{\pi_T(r)}(a) - t_0\big)\, H_{\pi_T, r}(a) \;\le\; \big(p_{\pi_T(r)}(a) - t_0\big)_+\, H_{\pi_T, r}(a) \;\le\; \big(p_{\pi_T(r)}(a) - t_0\big)_+\, h\!\big(p_{\pi_T(r)}(a)\big).$$
代入 (4) 式左边，得对一切 $a \in \mathrm{supp}(A_S)$：
$$\sum_{r=k+1}^{N} \big(p_{\pi_T(r)}(a) - t_0\big)_+\, h\!\big(p_{\pi_T(r)}(a)\big) \;\ge\; (c_{42} - t_0)\sum_{r=k+1}^{N} H_{\pi_T, r}(a) \;-\; (1 - c_{42})\, H\!\big(A_{\bar T} \mid A_S = a, A_{T\setminus S}\big). \tag{5}$$

**第 4 步：对 $a \sim A_S$ 与 $\pi_T \sim \mathrm{Unif}(S_T)$ 依次取期望并利用置换对称性。**  
先固定 $\pi_T$ 对 $a \sim A_S$ 取期望：
- $\mathbb{E}_{a\sim A_S}\big[H_{\pi_T, r}(a)\big] = H\!\big(A_{\pi_T(r)} \mid A_{\pi_T(\le r-1)}\big)$；
- 因 $S \sqcup (T \setminus S) = T$，有 $\mathbb{E}_{a\sim A_S}\big[H(A_{\bar T} \mid A_S = a, A_{T\setminus S})\big] = H(A_{\bar T} \mid A_T) = N B$。

于是 (5) 式化为
$$\sum_{r=k+1}^{N} \mathbb{E}_{A_{\pi_T(\le k)}}\!\Big[\big(\mathbb{P}[A_{\pi_T(r)}=1 \mid A_{\pi_T(\le k)}] - t_0\big)_+\, h\!\big(\mathbb{P}[A_{\pi_T(r)}=1 \mid A_{\pi_T(\le k)}]\big)\Big] \;\ge\; (c_{42} - t_0)\sum_{r=k+1}^{N} H\!\big(A_{\pi_T(r)} \mid A_{\pi_T(\le r-1)}\big) \;-\; (1 - c_{42}) N B.$$
最后对 $\pi_T \sim \mathrm{Unif}(S_T)$ 取期望：
- **左边**：对每一个 $r \in \{k+1,\dots,N\}$，在均匀随机排列 $\pi_T$ 中对换位置 $k+1$ 与 $r$ 不改变前缀集合 $S = \pi_T(\le k)$，故二元组 $\big(\pi_T(\le k),\, \pi_T(r)\big)$ 与 $\big(\pi_T(\le k),\, \pi_T(k+1)\big)$ 同分布。因此左边的 $N - k$ 项具有完全相同的期望，每一项皆等于 $q_k$，总和为 $(N - k)\, q_k$；
- **右边**：令 $j = r - 1 \in \{k,\dots,N-1\}$，各项期望恰为 $h_j$，而 $(1 - c_{42}) N B$ 与 $\pi_T$ 无关。

从而
$$(N - k)\, q_k \;\ge\; (c_{42} - t_0)\sum_{j=k}^{N-1} h_j \;-\; (1 - c_{42})\, N B.$$
两边同除以 $N - k > 0$，即证得
$$q_k \;\ge\; \frac{c_{42} - t_0}{N - k}\sum_{j=k}^{N-1} h_j \;-\; (1 - c_{42})\frac{N}{N - k}\, B. \qquad \square$$