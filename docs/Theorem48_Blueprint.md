# 定理 48（$\max_{1\le i\le n} p_i > \frac{19159}{50000}$）可形式化完整证明蓝图

> **日期**：2026-12-02  
> **目标**：为 Frankl 并闭集猜想（Union-Closed Sets Conjecture, 1979）的 Checkpoint 19 无条件全维度下界（定理 48）提供面向 Lean 4 / Mathlib 形式化的人类可读完整证明蓝图，补全 `Theorems_46_47_Complete_Proofs.md` 之外的全部 5 个核心环节。  
> **依赖前置文档**：`docs/Theorems_46_47_Complete_Proofs.md`（定理 46 与定理 47 完整证明）  
> **对应验证代码与数据**：  
> - `verification/certify_thm42_fast.py`  
> - `certificates/cp19_clean_certs_0383180.npz`  
> - `verification/cp19_cert_engine.py`  
> - `verification/verify_cp19_part1_continuum.py`  
> - `verification/verify_cp19_part2_all_N.py`

---

## 0. 全局记号、约定与精确有理常数表

### 0.1 公共记号

- 设 $n \in \mathbb{Z}_{\ge 1}$，$\mathcal{F} \subseteq \{0,1\}^n$ 为有限并闭集族（对任意 $a, b \in \mathcal{F}$，按位或 $a \vee b \in \mathcal{F}$），且满足 $|\mathcal{F}| \ge 2$。
- 令 $A = (A_1, \dots, A_n) \sim \mathrm{Unif}(\mathcal{F})$。对每个坐标 $i \in [n] := \{1, \dots, n\}$，定义边际概率
  $$p_i := \mathbb{P}[A_i = 1] = \frac{|\{a \in \mathcal{F} : a_i = 1\}|}{|\mathcal{F}|} \in [0, 1].$$
- 对任意概率分布，Shannon 熵一律以 $2$ 为底：$H(X) := -\sum_x \mathbb{P}[X=x] \log_2 \mathbb{P}[X=x]$（约定 $0 \log_2 0 = 0$）。
- 二元熵函数 $h : [0, 1] \to [0, 1]$ 定义为
  $$h(t) := -t \log_2 t - (1-t) \log_2(1-t), \qquad h(0) = h(1) = 0.$$
  其基本性质（在 Mathlib 实分析中为标准事实）：$h$ 在 $[0,1]$ 上连续、严格凹、对称（$h(t)=h(1-t)$），在 $[0, 1/2]$ 上严格递增，在 $[1/2, 1]$ 上严格递减，最大值为 $h(1/2) = 1$；在 $(0,1)$ 上光滑且
  $$h'(t) = \log_2\!\left(\frac{1-t}{t}\right) = \frac{\ln(1-t) - \ln t}{\ln 2}, \qquad h''(t) = -\frac{1}{(\ln 2)\, t(1-t)} < 0.$$
- 对任意有限集族上的随机向量 $A$、坐标排列 $\sigma = (s_1, \dots, s_n)$（或前缀 $S \subseteq [n]$ 与坐标 $j \notin S$），定义条件概率随机变量
  $$X_{j \mid S} := \mathbb{P}[A_j = 1 \mid A_S] \in [0, 1],$$
  其分布为 $[0,1]$ 上的有限支集 Borel 概率测度 $\mu_{j \mid S}$。由条件熵定义，
  $$\int_0^1 x\, d\mu_{j \mid S}(x) = \mathbb{E}[X_{j \mid S}] = p_j, \qquad \int_0^1 h(x)\, d\mu_{j \mid S}(x) = \mathbb{E}[h(X_{j \mid S})] = H(A_j \mid A_S).$$
- 对 $x, y \in [0,1]$ 与 $\theta \in [0, 1]$，定义混合并概率与并熵核：
  $$u_0(x, y) := x + y - xy = 1 - (1-x)(1-y),$$
  $$r_\theta(x, y) := \theta \max(x, y) + (1 - \theta)\, u_0(x, y),$$
  $$R_0(x, y) := h(u_0(x, y)), \qquad R_\theta(x, y) := h(r_\theta(x, y)).$$
- 对任意 $[0, 1]$ 上概率测度 $\mu$，记
  $$H(\mu) := \int_0^1 h(x)\, d\mu(x), \qquad \psi_{t_0}(x) := (x - t_0)_+\, h(x), \qquad \Psi_{t_0}(\mu) := \int_0^1 \psi_{t_0}(x)\, d\mu(x),$$
  其中 $(u)_+ := \max(u, 0)$。
- 对任意实对称矩阵 $M \in \mathbb{R}^{d \times d}$，$M \succeq 0$ 表示半正定（对一切 $v \in \mathbb{R}^d$ 有 $v^\top M v \ge 0$）；对同阶对称矩阵 $M_1, M_2$，$M_1 \succeq M_2$ 表示 $M_1 - M_2 \succeq 0$。对 $[0, 1]^2$ 上对称有限支集测度 $J$ 与 $\mu \otimes \mu$，记 $J \succeq \mu \otimes \mu$ 表示：对一切有界 Borel 函数 $\varphi : [0,1] \to \mathbb{R}$，均有
  $$\iint_{[0,1]^2} \varphi(x)\varphi(y)\, dJ(x, y) \ge \iint_{[0,1]^2} \varphi(x)\varphi(y)\, d(\mu \otimes \mu)(x, y) = \left(\int_0^1 \varphi(x)\, d\mu(x)\right)^2.$$

### 0.2 全局精确有理常数表

本证明中所有标量参数均为精确有理数（所有有理值已逐项与 `certify_thm42_fast.py`、`cp19_clean_certs_0383180.npz`、`verify_cp19_part2_all_N.py` 源码核对）：

| 符号 | 精确有理数 | 十进制表示 | 角色与来源 |
| :--- | :--- | :--- | :--- |
| $\theta_{42}$ | $\dfrac{5302282237}{50000000000} = \dfrac{10604564474}{10^{11}}$ | `0.10604564474` | 定理 42 的混合耦合参数（`certify_thm42_fast.py` 第 66 行） |
| $c_{42}$ | $\dfrac{382885259}{1000000000}$ | `0.382885259` | 定理 42 的加权熵常数（`certify_thm42_fast.py` 第 67 行） |
| $\lambda_{42}$ | $\dfrac{1}{2(1 - c_{42})} = \dfrac{500000000}{617114741}$ | `0.8102220977411395...` | 定理 42 的独立/混合凸组合权重 |
| $\varepsilon_{42}$ | $\dfrac{1}{10000}$ | `0.0001` | 定理 42 内部盒子与解析边界的分割阈值 |
| $p_{\lim}$ | $\dfrac{19159}{50000}$ | `0.383180000` | 定理 48 目标下界（`cp19_clean_certs_0383180.npz`） |
| $H_{\max}^{\mathbb{Q}}$ | $\dfrac{480129}{500000} = \dfrac{960258}{10^6}$ | `0.960258` | 严格有理上界：$h(p_{\lim}) = 0.96025702855... < H_{\max}^{\mathbb{Q}}$（余量 $9.714 \times 10^{-7}$） |
| $\lambda$ | $\dfrac{209}{250}$ | `0.836` | 定理 48 根部耦合独立权重 |
| $\theta$ | $\dfrac{4}{25}$ | `0.160` | 定理 48 根部耦合 $\mathrm{mix}(\theta)$ 参数 |
| $t_0$ | $\dfrac{83}{250}$ | `0.332` | 定理 47 铰链阈值（满足 $0 < t_0 < c_{42}$） |
| $\delta$ | $\dfrac{3}{10}$ | `0.30` | 阈值贪心算法的活跃熵门槛 |
| $H_c$ | $\dfrac{21}{25}$ | `0.84` | 高熵盈余阈值（`chi84` 证书） |
| $L_{\mathrm{fl}}$ | $\dfrac{33083}{50000000}$ | `0.00066166` | 证书 1：全局负损耗下界常数 |
| $c_s$ | $\dfrac{94691}{2000000}$ | `0.0473455` | 证书 2：大坐标盈余系数 |
| $g_t$ | $\dfrac{152303}{10000000}$ | `0.0152303` | 证书 3：低熵尾步正增益系数 |
| $\chi_{84}$ | $\dfrac{36061}{2000000}$ | `0.0180305` | 证书 4：高熵步正增益系数 |
| $N_0$ | $1300$ | `1300` | 解析连续对偶统一覆盖阈值（$N \ge N_0$） |

> **注（有理上界 $H_{\max}^{\mathbb{Q}}$ 与代码 `H_max_hi` 的关系）**：代码 `verify_cp19_part2_all_N.py` 使用向外舍入上界 `H_max_hi = h_pt_hi(p_lim) ≈ 0.960257028551`。因为 $h(p_{\lim}) < H_{\max}^{\mathbb{Q}} = \frac{480129}{500000}$，若在 Lean 中直接以精确有理数 $H_{\max}^{\mathbb{Q}}$ 替代 $h(p_{\lim})$，仅需验证单点不等式 $h\!\left(\frac{19159}{50000}\right) < \frac{480129}{500000}$（余量近 $10^{-6}$），且后面第 4.3 节已证实精确有理连续对偶在 $H_{\max}^{\mathbb{Q}}$ 下仍有严格正余量。

---

## 1. 请求 1：定理 42 的完整证明（整条链的地基）

本节建立整条证明链的地基：**定理 42**。其依赖链为：
`引理 L1.1 (引理 42A)` $+$ `引理 L1.2 (定理 44)` $+$ `引理 L1.3 (耦合基本熵不等式)` $+$ `引理 L1.4 (二元函数不等式 F_42 >= 0)` $\Longrightarrow$ `定理 42`。

---

### 1.1 引理 L1.1（引理 42A：NSD 核恒等式与严格测度积分交换）

- **依赖**：仅依赖基础微积分（幂级数、Weierstrass M 判别法、控制收敛定理）。
- **精确陈述**：定义核函数 $K_2 : [0, 1]^2 \to \mathbb{R}$ 为
  $$K_2(x, y) := h(x + y - xy) - (1 - y)\, h(x) - (1 - x)\, h(y),$$
  并令 $f_m(t) := (1 - t) - (1 - t)^m$（$m \in \mathbb{Z}_{\ge 2}$，$t \in [0, 1]$）。则：
  1. 对一切 $(x, y) \in [0, 1]^2$，级数
     $$K_2(x, y) = -\frac{1}{\ln 2} \sum_{m=2}^{\infty} \frac{f_m(x)\, f_m(y)}{m(m-1)}$$
     绝对且一致收敛，并处处成立。特别地，$K_2(x, y) \le 0$ 处处成立。
  2. 对任意有限带号 Borel 测度 $\sigma$（作用于 $[0,1]^2$），若 $\sigma$ 满足半正定性（即对一切连续函数 $\varphi : [0,1] \to \mathbb{R}$ 有 $\iint_{[0,1]^2} \varphi(x)\varphi(y)\, d\sigma(x,y) \ge 0$），则
     $$\iint_{[0,1]^2} K_2(x, y)\, d\sigma(x, y) = -\frac{1}{\ln 2}\sum_{m=2}^{\infty} \frac{1}{m(m-1)} \iint_{[0,1]^2} f_m(x) f_m(y)\, d\sigma(x, y) \le 0.$$
     特别地，若概率测度 $J$ 与 $\mu \otimes \mu$ 满足 $J \succeq \mu \otimes \mu$（令 $\sigma := J - \mu \otimes \mu$），则
     $$\iint_{[0,1]^2} K_2(x, y)\, dJ(x, y) \le \iint_{[0,1]^2} K_2(x, y)\, d(\mu \otimes \mu)(x, y).$$

- **完整证明**：
  **第 1 步（边界情形）**：若 $x \in \{0, 1\}$ 或 $y \in \{0, 1\}$：
  - 当 $x = 0$ 时，$K_2(0, y) = h(y) - (1-y)h(0) - 1 \cdot h(y) = 0$，且对一切 $m \ge 2$，$f_m(0) = 1 - 1^m = 0$，右侧为 $0$。
  - 当 $x = 1$ 时，$K_2(1, y) = h(1) - (1-y)h(1) - 0 \cdot h(y) = 0$，且对一切 $m \ge 2$，$f_m(1) = 0 - 0^m = 0$，右侧为 $0$。
  - 由 $K_2$ 与右侧关于 $(x, y)$ 的对称性，$y \in \{0, 1\}$ 同理成立。

  **第 2 步（内部区域 $(x, y) \in (0, 1)^2$ 的精确代数展开）**：  
  令 $u := 1 - x \in (0, 1)$，$v := 1 - y \in (0, 1)$，则 $x + y - xy = 1 - uv \in (0, 1)$。写出 $\ln 2 \cdot K_2(x, y)$：
  $$\begin{aligned}
  (\ln 2)\, K_2(x, y)
  &= \big[-(1-uv)\ln(1-uv) - uv\ln(uv)\big] \\
  &\quad - v\big[-(1-u)\ln(1-u) - u\ln u\big] - u\big[-(1-v)\ln(1-v) - v\ln v\big].
  \end{aligned}$$
  首先观察所有 $w \ln w$ 项精确相消：
  $$-uv\ln(uv) + vu\ln u + uv\ln v = -uv(\ln u + \ln v) + uv\ln u + uv\ln v = 0.$$
  因此剩余三项为：
  $$(\ln 2)\, K_2(x, y) = -(1 - uv)\ln(1 - uv) + v(1 - u)\ln(1 - u) + u(1 - v)\ln(1 - v).$$
  现对任意 $w \in (0, 1)$ 展开 $-(1-w)\ln(1-w)$。由 Mercator 级数 $-\ln(1-w) = \sum_{k=1}^{\infty} \frac{w^k}{k}$（对 $|w| < 1$ 绝对收敛）：
  $$-(1-w)\ln(1-w) = \sum_{k=1}^{\infty} \frac{w^k}{k} - \sum_{k=1}^{\infty} \frac{w^{k+1}}{k} = w + \sum_{m=2}^{\infty} \left(\frac{1}{m} - \frac{1}{m-1}\right) w^m = w - \sum_{m=2}^{\infty} \frac{w^m}{m(m-1)}.$$
  其中将两个绝对收敛级数按同次幂合并由绝对收敛级数的线性性与重排不变性严格保证（对任意 $w \in (0,1)$，$\sum_{k=1}^{\infty} w^k/k < \infty$）。将上式分别代入 $w = uv$、$w = u$、$w = v$：
  $$\begin{aligned}
  (\ln 2)\, K_2(x, y)
  &= \left(uv - \sum_{m=2}^{\infty} \frac{u^m v^m}{m(m-1)}\right)
   - v\left(u - \sum_{m=2}^{\infty} \frac{u^m}{m(m-1)}\right)
   - u\left(v - \sum_{m=2}^{\infty} \frac{v^m}{m(m-1)}\right) \\
  &= -uv + \sum_{m=2}^{\infty} \frac{v u^m + u v^m - u^m v^m}{m(m-1)}.
  \end{aligned}$$
  再利用裂项恒等式 $\sum_{m=2}^{\infty} \frac{1}{m(m-1)} = \sum_{m=2}^{\infty} \left(\frac{1}{m-1} - \frac{1}{m}\right) = 1$，将 $-uv$ 写作 $-\sum_{m=2}^{\infty} \frac{uv}{m(m-1)}$。因上述四个无穷级数的第 $m$ 项绝对值均被 $\frac{1}{m(m-1)}$ 控制（且 $\sum_{m=2}^{\infty} \frac{1}{m(m-1)} = 1 < \infty$），故四者均绝对收敛，可逐项合并得：
  $$\begin{aligned}
  (\ln 2)\, K_2(x, y)
  &= \sum_{m=2}^{\infty} \frac{-uv + v u^m + u v^m - u^m v^m}{m(m-1)} \\
  &= -\sum_{m=2}^{\infty} \frac{(u - u^m)(v - v^m)}{m(m-1)} = -\sum_{m=2}^{\infty} \frac{f_m(x)\, f_m(y)}{m(m-1)}.
  \end{aligned}$$
  两边同除以 $\ln 2 > 0$ 即得结论 (1) 的等式。又因对一切 $t \in [0,1]$ 和 $m \ge 2$ 有 $0 \le (1-t)^m \le 1-t$，故 $f_m(t) \in [0, 1]$，从而 $K_2(x, y) \le 0$。

  **第 3 步（一致收敛与积分求和交换）**：  
  对一切 $(x, y) \in [0, 1]^2$ 和 $m \ge 2$，因 $0 \le f_m(x) \le 1$ 且 $0 \le f_m(y) \le 1$，有
  $$\left|\frac{f_m(x)\, f_m(y)}{m(m-1)}\right| \le \frac{1}{m(m-1)}, \qquad \sum_{m=2}^{\infty} \frac{1}{m(m-1)} = 1 < \infty.$$
  由 Weierstrass M 判别法，部分和 $S_M(x, y) := -\frac{1}{\ln 2}\sum_{m=2}^{M} \frac{f_m(x) f_m(y)}{m(m-1)}$ 在 $[0, 1]^2$ 上一致收敛于 $K_2(x, y)$，且被常数 $\frac{1}{\ln 2}$ 一致控制。对任意有限带号 Borel 测度 $\sigma$（总变差 $|\sigma|([0,1]^2) < \infty$），常数函数 $\frac{1}{\ln 2}$ 关于 $|\sigma|$ 可积，故由控制收敛定理（或直接由一致收敛与有限总变差）：
  $$\iint_{[0,1]^2} K_2(x, y)\, d\sigma(x, y) = \lim_{M\to\infty} \iint_{[0,1]^2} S_M(x, y)\, d\sigma(x, y) = -\frac{1}{\ln 2}\sum_{m=2}^{\infty} \frac{1}{m(m-1)} \iint_{[0,1]^2} f_m(x) f_m(y)\, d\sigma(x, y).$$
  若 $\sigma$ 半正定，则对每个连续函数 $f_m$ 有 $\iint f_m(x) f_m(y)\, d\sigma(x,y) \ge 0$，故级数每一项非正，总和 $\le 0$。$\square$

---

### 1.2 因果混合耦合 $\mathrm{mix}(\theta)$ 的精确构造与引理 L1.2（定理 44：Loewner 单调性）

#### 因果混合耦合 $\mathrm{mix}(\theta)$ 的精确定义

固定有限非空集族 $\mathcal{F} \subseteq \{0, 1\}^n$（不要求并闭）、坐标序 $(1, 2, \dots, n)$（一般排列 $\sigma$ 仅是重标号），以及参数 $\theta \in [0, 1]$。令 $A \sim \mathrm{Unif}(\mathcal{F})$。对每个步数 $k \in \{1, \dots, n\}$ 和每个合法前缀 $a \in \{0, 1\}^{k-1}$（即 $\mathbb{P}[A_{<k} = a] > 0$，其中 $A_{<k} := (A_1, \dots, A_{k-1})$），记一步条件概率：
$$x_k(a) := \mathbb{P}[A_k = 1 \mid A_{<k} = a] \in [0, 1].$$
（若 $\mathbb{P}[A_{<k} = a] = 0$，约定 $x_k(a) := 0$。）

按如下方式构造联合随机向量 $(A, B) \in \{0,1\}^n \times \{0,1\}^n$，记其分布为 $\mathrm{mix}(\theta)$：
1. 取相互独立且各步独立的辅助随机变量族 $\{(C_k, U_k, V_k)\}_{k=1}^{n}$，其中 $C_k \sim \mathrm{Bern}(\theta)$，$U_k, V_k \sim \mathrm{Unif}[0, 1]$，三者相互独立。
2. 对 $k = 1, 2, \dots, n$ 依次递归生成 $(A_k, B_k)$：给定已生成的前缀 $(A_{<k}, B_{<k}) = (a, b)$，
   - 若 $C_k = 1$（**共单调步**，概率 $\theta$），令
     $$A_k := \mathbf{1}_{\{U_k < x_k(a)\}}, \qquad B_k := \mathbf{1}_{\{U_k < x_k(b)\}};$$
   - 若 $C_k = 0$（**独立步**，概率 $1 - \theta$），令
     $$A_k := \mathbf{1}_{\{U_k < x_k(a)\}}, \qquad B_k := \mathbf{1}_{\{V_k < x_k(b)\}}.$$

**基本性质核验**：
1. **合法自耦合**：对每个 $k$，无论 $C_k = 0$ 还是 $C_k = 1$，均有 $\mathbb{P}[A_k = 1 \mid A_{<k} = a, B_{<k} = b] = \mathbb{P}[U_k < x_k(a)] = x_k(a)$，只依赖 $a$ 而不依赖 $b$；同理 $\mathbb{P}[B_k = 1 \mid A_{<k} = a, B_{<k} = b] = x_k(b)$。对 $k$ 归纳即得 $A \sim \mathrm{Unif}(\mathcal{F})$ 且 $B \sim \mathrm{Unif}(\mathcal{F})$（且 $\mathrm{mix}(\theta)$ 关于 $(A, B)$ 对称）。
2. **一步并概率精确等于 $r_\theta$**：给定 $(A_{<k}, B_{<k}) = (a, b)$，记 $x = x_k(a), y = x_k(b)$：
   - 当 $C_k = 1$ 时，$A_k \vee B_k = 1 \iff \{U_k < x\} \cup \{U_k < y\} \iff U_k < \max(x, y)$，概率为 $\max(x, y)$；
   - 当 $C_k = 0$ 时，$A_k \vee B_k = 1 \iff \{U_k < x\} \cup \{V_k < y\}$，概率为 $x + y - xy = u_0(x, y)$。
   因此：
   $$\mathbb{P}[A_k \vee B_k = 1 \mid A_{<k} = a, B_{<k} = b] = \theta \max(x, y) + (1 - \theta)(x + y - xy) = r_\theta(x_k(a), x_k(b)).$$
3. **前缀联合矩阵与推前核 $J_{\theta, k}$**：对每个 $k \in \{1, \dots, n\}$，定义前缀联合分布矩阵 $J_\theta^{(k)} \in \mathbb{R}^{2^{k-1} \times 2^{k-1}}$：
   $$\big(J_\theta^{(k)}\big)_{a, b} := \mathbb{P}_{\mathrm{mix}(\theta)}[A_{<k} = a,\; B_{<k} = b], \qquad a, b \in \{0, 1\}^{k-1}.$$
   （当 $k = 1$ 时，$\{0,1\}^0 = \{\emptyset\}$，$J_\theta^{(1)} = [1] \in \mathbb{R}^{1 \times 1}$。）定义第 $k$ 步条件概率对 $(x_k(A_{<k}), x_k(B_{<k}))$ 在 $[0, 1]^2$ 上的推前概率测度为
   $$J_{\theta, k} := \sum_{a, b \in \{0,1\}^{k-1}} \big(J_\theta^{(k)}\big)_{a, b}\, \delta_{(x_k(a),\, x_k(b))}.$$
   当 $\theta = 0$ 时，$A, B$ 完全独立，故 $J_0^{(k)} = \pi^{(k)} (\pi^{(k)})^\top$（其中 $\pi^{(k)}_a := \mathbb{P}[A_{<k} = a]$），从而 $J_{0, k} = \mu_k \otimes \mu_k$，这里 $\mu_k := \sum_{a} \pi^{(k)}_a \delta_{x_k(a)}$ 是 $x_k(A_{<k})$ 的边际分布。且对一切 $\theta \in [0, 1]$，$J_{\theta, k}$ 的两个边际分布均为 $\mu_k$。

---

#### 引理 L1.2（定理 44：因果混合耦合的 Loewner 单调性）

- **依赖**：线性代数标准定理（Kronecker 积保半正定性与 Schur 乘积定理：若 $M, N \succeq 0$ 同阶，则 Hadamard 积 $M \odot N \succeq 0$）。
- **精确陈述**：对任意有限非空集族 $\mathcal{F} \subseteq \{0, 1\}^n$、任意步数 $k \in \{1, \dots, n\}$ 与任意 $0 \le \theta_1 \le \theta_2 \le 1$，均有矩阵 Loewner 序不等式：
  $$J_{\theta_2}^{(k)} \succeq J_{\theta_1}^{(k)} \succeq 0.$$
  推论（令 $\theta_1 = 0, \theta_2 = \theta$ 并推前至 $[0,1]^2$）：对一切 $\theta \in [0, 1]$ 与 $k \in \{1, \dots, n\}$，
  $$J_{\theta, k} \succeq \mu_k \otimes \mu_k,$$
  即对一切有界（或仅有限支集上定义的）函数 $\varphi : [0, 1] \to \mathbb{R}$，均有
  $$\iint_{[0,1]^2} \varphi(x)\varphi(y)\, dJ_{\theta, k}(x, y) \ge \left(\int_0^1 \varphi(x)\, d\mu_k(x)\right)^2.$$

- **完整证明**：
  **第 1 步（单步转移核的递推公式）**：  
  对每个 $k \in \{1, \dots, n-1\}$，将长度 $k$ 的前缀写成 $(\alpha, a) \in \{0, 1\} \times \{0, 1\}^{k-1}$，其中 $a$ 为前 $k-1$ 位，$\alpha$ 为第 $k$ 位。定义 $2^k \times 2^k$ 转移概率矩阵 $\mathcal{T}_\theta^{(k)}$：
  $$\big(\mathcal{T}_\theta^{(k)}\big)_{(\alpha, a),\, (\beta, b)} := \mathbb{P}_{\mathrm{mix}(\theta)}[A_k = \alpha,\; B_k = \beta \mid A_{<k} = a,\; B_{<k} = b].$$
  由 $\mathrm{mix}(\theta)$ 的马尔可夫递推定义，
  $$\big(J_\theta^{(k+1)}\big)_{(\alpha, a),\, (\beta, b)} = \big(J_\theta^{(k)}\big)_{a, b} \cdot \big(\mathcal{T}_\theta^{(k)}\big)_{(\alpha, a),\, (\beta, b)},$$
  写成矩阵形式即：
  $$J_\theta^{(k+1)} = \big(\mathbf{1}_{2\times 2} \otimes J_\theta^{(k)}\big) \odot \mathcal{T}_\theta^{(k)},$$
  其中 $\mathbf{1}_{2\times 2} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix} \succeq 0$，$\otimes$ 为 Kronecker 积，$\odot$ 为逐元素 Hadamard 积。

  **第 2 步（单步转移矩阵的 Loewner 单调性与半正定性）**：  
  按 $C_k \in \{0, 1\}$ 展开，有
  $$\mathcal{T}_\theta^{(k)} = (1 - \theta)\, \mathcal{T}_{\mathrm{indep}}^{(k)} + \theta\, \mathcal{T}_{\mathrm{como}}^{(k)}.$$
  对每个指标 $(\alpha, a) \in \{0, 1\} \times \{0, 1\}^{k-1}$，定义 $[0, 1]$ 上的示性函数：
  $$\psi_{(\alpha, a)}(u) := \begin{cases} \mathbf{1}_{\{u < x_k(a)\}}, & \alpha = 1, \\ \mathbf{1}_{\{u \ge x_k(a)\}}, & \alpha = 0. \end{cases}$$
  令 $U \sim \mathrm{Unif}[0, 1]$，直接验证：
  - $\mathbb{E}[\psi_{(\alpha, a)}(U)] = \mathbb{P}[A_k = \alpha \mid A_{<k} = a]$，从而
    $$\big(\mathcal{T}_{\mathrm{indep}}^{(k)}\big)_{(\alpha, a),\, (\beta, b)} = \mathbb{E}[\psi_{(\alpha, a)}(U)] \cdot \mathbb{E}[\psi_{(\beta, b)}(U)];$$
  - $\big(\mathcal{T}_{\mathrm{como}}^{(k)}\big)_{(\alpha, a),\, (\beta, b)} = \mathbb{E}[\psi_{(\alpha, a)}(U)\, \psi_{(\beta, b)}(U)]$。

  现在对任意向量 $c \in \mathbb{R}^{2^k}$，定义随机变量 $Z(U) := \sum_{\alpha, a} c_{(\alpha, a)}\, \psi_{(\alpha, a)}(U)$。则：
  1. $c^\top \mathcal{T}_{\mathrm{indep}}^{(k)} c = \big(\mathbb{E}[Z(U)]\big)^2 \ge 0$，故 $\mathcal{T}_{\mathrm{indep}}^{(k)} \succeq 0$；
  2. $c^\top \big(\mathcal{T}_{\mathrm{como}}^{(k)} - \mathcal{T}_{\mathrm{indep}}^{(k)}\big) c = \mathbb{E}[Z(U)^2] - \big(\mathbb{E}[Z(U)]\big)^2 = \mathrm{Var}(Z(U)) \ge 0$，故 $\mathcal{T}_{\mathrm{como}}^{(k)} \succeq \mathcal{T}_{\mathrm{indep}}^{(k)} \succeq 0$。

  由此对一切 $0 \le \theta_1 \le \theta_2 \le 1$ 立刻得到：
  $$\mathcal{T}_{\theta_2}^{(k)} - \mathcal{T}_{\theta_1}^{(k)} = (\theta_2 - \theta_1)\big(\mathcal{T}_{\mathrm{como}}^{(k)} - \mathcal{T}_{\mathrm{indep}}^{(k)}\big) \succeq 0, \qquad \text{且} \qquad \mathcal{T}_{\theta_1}^{(k)} \succeq 0.$$

  **第 3 步（对步数 $k$ 归纳）**：  
  - **基础情形 $k = 1$**：$J_{\theta_2}^{(1)} = J_{\theta_1}^{(1)} = [1] \succeq 0$，结论成立。
  - **归纳步骤**：假设 $J_{\theta_2}^{(k)} \succeq J_{\theta_1}^{(k)} \succeq 0$。分解：
    $$J_{\theta_2}^{(k+1)} - J_{\theta_1}^{(k+1)} = \big(\mathbf{1}_{2\times 2} \otimes (J_{\theta_2}^{(k)} - J_{\theta_1}^{(k)})\big) \odot \mathcal{T}_{\theta_2}^{(k)} + \big(\mathbf{1}_{2\times 2} \otimes J_{\theta_1}^{(k)}\big) \odot \big(\mathcal{T}_{\theta_2}^{(k)} - \mathcal{T}_{\theta_1}^{(k)}\big).$$
    由 Kronecker 积保半正定性（$\mathbf{1}_{2\times 2} \succeq 0$）得 $\mathbf{1}_{2\times 2} \otimes (J_{\theta_2}^{(k)} - J_{\theta_1}^{(k)}) \succeq 0$ 且 $\mathbf{1}_{2\times 2} \otimes J_{\theta_1}^{(k)} \succeq 0$；由第 2 步得 $\mathcal{T}_{\theta_2}^{(k)} \succeq 0$ 且 $\mathcal{T}_{\theta_2}^{(k)} - \mathcal{T}_{\theta_1}^{(k)} \succeq 0$。由 Schur 乘积定理，上式右侧两项均半正定，故其和半正定，即 $J_{\theta_2}^{(k+1)} \succeq J_{\theta_1}^{(k+1)}$。同理 $J_{\theta_1}^{(k+1)} = (\mathbf{1}_{2\times 2} \otimes J_{\theta_1}^{(k)}) \odot \mathcal{T}_{\theta_1}^{(k)} \succeq 0$。

  **第 4 步（推前至 $[0,1]^2$）**：  
  取 $\theta_1 = 0, \theta_2 = \theta$。对任意函数 $\varphi : [0, 1] \to \mathbb{R}$，定义向量 $v \in \mathbb{R}^{2^{k-1}}$ 为 $v_a := \varphi(x_k(a))$。则
  $$\iint_{[0,1]^2} \varphi(x)\varphi(y)\, d(J_{\theta, k} - \mu_k \otimes \mu_k)(x, y) = v^\top \big(J_\theta^{(k)} - J_0^{(k)}\big) v \ge 0.$$
  证毕。$\square$

---

### 1.3 引理 L1.3（并闭集族的耦合基本熵不等式）

- **依赖**：仅依赖并闭性、Shannon 熵链式法则、条件化降熵以及 $\mathrm{mix}(\theta)$ 的性质。
- **精确陈述**：设 $\mathcal{F} \subseteq \{0, 1\}^n$ 为有限非空并闭集族，$A \sim \mathrm{Unif}(\mathcal{F})$，固定坐标排列 $\sigma = (s_1, \dots, s_n)$（无妨重标号为 $(1, \dots, n)$）。令 $p_k := \mathbb{P}[A_k = 1]$，$H_k := H(A_k \mid A_{<k}) = H(\mu_k)$。则对一切 $\theta \in [0, 1]$，有：
  $$H(A) \ge \sum_{k=1}^{n} \iint_{[0,1]^2} R_\theta(x, y)\, dJ_{\theta, k}(x, y).$$
  特别地，当 $\theta = 0$（独立耦合）时，有精确恒等变形：
  $$H(A) \ge \sum_{k=1}^{n} \left[ 2(1 - p_k) H_k + \iint_{[0,1]^2} K_2(x, y)\, d(\mu_k \otimes \mu_k)(x, y) \right].$$

- **完整证明**：
  令 $(A, B) \sim \mathrm{mix}(\theta)$。因 $A, B \in \mathcal{F}$ 且 $\mathcal{F}$ 并闭，故随机向量 $A \vee B$ 取值于 $\mathcal{F}$ 内。因为均匀分布极大化有限支撑 $\mathcal{F}$ 上的 Shannon 熵，有：
  $$H(A) = \log_2 |\mathcal{F}| \ge H(A \vee B).$$
  对 $H(A \vee B)$ 按坐标序 $(1, \dots, n)$ 用链式法则展开，并对第 $k$ 步附加条件 $(A_{<k}, B_{<k})$（利用条件化降熵，且 $(A \vee B)_{<k}$ 是 $(A_{<k}, B_{<k})$ 的确定性函数）：
  $$\begin{aligned}
  H(A \vee B)
  &= \sum_{k=1}^{n} H\big(A_k \vee B_k \mid (A \vee B)_{<k}\big) \\
  &\ge \sum_{k=1}^{n} H\big(A_k \vee B_k \mid A_{<k}, B_{<k}\big) \\
  &= \sum_{k=1}^{n} \sum_{a, b \in \{0,1\}^{k-1}} \big(J_\theta^{(k)}\big)_{a, b}\, h\Big(\mathbb{P}[A_k \vee B_k = 1 \mid A_{<k} = a, B_{<k} = b]\Big) \\
  &= \sum_{k=1}^{n} \sum_{a, b \in \{0,1\}^{k-1}} \big(J_\theta^{(k)}\big)_{a, b}\, h\big(r_\theta(x_k(a), x_k(b))\big) \\
  &= \sum_{k=1}^{n} \iint_{[0,1]^2} R_\theta(x, y)\, dJ_{\theta, k}(x, y).
  \end{aligned}$$
  当 $\theta = 0$ 时，$J_{0, k} = \mu_k \otimes \mu_k$ 且 $R_0(x, y) = h(x + y - xy) = (1-y)h(x) + (1-x)h(y) + K_2(x, y)$。关于 $\mu_k \otimes \mu_k$ 积分并使用 Fubini 定理：
  $$\iint (1-y)h(x)\, d\mu_k(x)\, d\mu_k(y) = \left(\int (1-y)\, d\mu_k(y)\right)\left(\int h(x)\, d\mu_k(x)\right) = (1 - p_k) H_k,$$
  同理 $\iint (1-x)h(y)\, d\mu_k(x)\, d\mu_k(y) = (1 - p_k) H_k$。合并即得第二个不等式。$\square$

---

### 1.4 引理 L1.4（定理 42 的二元函数不等式 $F_{42}(x, y) \ge 0$）

- **依赖**：引理 L1.1（用于解析边界估计）$+$ 有限盒子区间算术验证（`certify_thm42_fast.py`，Lean 中由 Arb 重做）。
- **精确陈述**：取精确有理常数
  $$\theta_{42} := \frac{5302282237}{50000000000}, \qquad c_{42} := \frac{382885259}{1000000000}, \qquad \lambda_{42} := \frac{1}{2(1 - c_{42})} = \frac{500000000}{617114741},$$
  定义对称连续函数 $F_{42} : [0, 1]^2 \to \mathbb{R}$：
  $$F_{42}(x, y) := \lambda_{42}\, K_2(x, y) + (1 - \lambda_{42})\, h\big(r_{\theta_{42}}(x, y)\big),$$
  其中 $K_2(x, y) = h(x + y - xy) - (1-y)h(x) - (1-x)h(y)$ 且 $r_{\theta_{42}}(x, y) = \theta_{42}\max(x, y) + (1 - \theta_{42})(x + y - xy)$。  
  则对一切 $(x, y) \in [0, 1]^2$，均有：
  $$F_{42}(x, y) \ge 0.$$

- **完整证明（解析边界 $+$ 内部严格区间验证）**：
  首先，因为 $F_{42}(x, y) = F_{42}(y, x)$ 对称，只需对上三角 $\{0 \le x \le y \le 1\}$ 证明 $F_{42}(x, y) \ge 0$。
  
  **第 0 步（精确退化边界 $x = 0$ 或 $y = 1$）**：  
  当 $x = 0$ 或 $y = 1$ 时，由引理 L1.1 第 1 步有 $K_2(x, y) = 0$，又 $h(r_{\theta_{42}}(x, y)) \ge 0$ 且 $1 - \lambda_{42} = \frac{117114741}{617114741} > 0$，故 $F_{42}(x, y) \ge 0$。下面设 $0 < x \le y < 1$，并记 $u := 1 - x \in (0, 1)$，$v := 1 - y \in (0, 1)$，$s := x + y - xy = 1 - uv \in (0, 1)$。

  **第 1 步（两条初等全局下界）**：
  - **估计 (A)**：对一切 $(x, y) \in (0, 1)^2$，有
    $$K_2(x, y) \ge -(x + y).$$
    *证明*：由引理 L1.1 第 2 步中 $w \ln w$ 项相消的恒等式，
    $$\begin{aligned}
    (\ln 2)\, K_2(x, y)
    &= -s\ln s + (1-y)x\ln x + (1-x)y\ln y \\
    &= (1-y)x\ln\frac{x}{s} + (1-x)y\ln\frac{y}{s} - xy\ln s,
    \end{aligned}$$
    其中最后一步用了恒等式 $s = (1-y)x + (1-x)y + xy$。因为 $0 < s < 1$，故 $-xy\ln s > 0$；又因 $s = x + y - xy < x + y$，故 $\ln\frac{x}{s} > \ln\frac{x}{x+y}$ 且 $\ln\frac{y}{s} > \ln\frac{y}{x+y}$；再因 $0 < 1-y < 1$、$0 < 1-x < 1$ 且 $\ln\frac{x}{x+y}, \ln\frac{y}{x+y} < 0$，放大系数的绝对值（去掉 $1-y$ 与 $1-x$）只会使负项更小，因此：
    $$(\ln 2)\, K_2(x, y) \ge x\ln\frac{x}{x+y} + y\ln\frac{y}{x+y} = -(x + y)(\ln 2)\, h\!\left(\frac{x}{x+y}\right) \ge -(x + y)\ln 2,$$
    最后一步用了 $h(p) \le 1$。除以 $\ln 2$ 即得 $K_2(x, y) \ge -(x + y)$。
  - **估计 (B)**：对一切 $(x, y) \in (0, 1)^2$，有
    $$0 \le -K_2(x, y) \le v(-x \log_2 x) \le \min\!\left(-x \log_2 x,\; \frac{v(1 - x)}{\ln 2}\right).$$
    *证明*：由引理 L1.1，对每个 $m \ge 2$ 有 $0 \le f_m(x) = u - u^m$ 且 $0 \le f_m(y) = v - v^m \le v$，故
    $$-K_2(x, y) = \frac{1}{\ln 2}\sum_{m=2}^{\infty} \frac{f_m(x) f_m(y)}{m(m-1)} \le \frac{v}{\ln 2}\sum_{m=2}^{\infty} \frac{u - u^m}{m(m-1)}.$$
    利用第 1.1 节已证级数 $\sum_{m=2}^{\infty} \frac{u}{m(m-1)} = u$ 与 $\sum_{m=2}^{\infty} \frac{u^m}{m(m-1)} = u + (1-u)\ln(1-u) = u + x\ln x$，相减即得 $\sum_{m=2}^{\infty} \frac{u - u^m}{m(m-1)} = -x\ln x$。故 $-K_2(x, y) \le v(-x\log_2 x)$。一方面 $v < 1$ 给出 $\le -x\log_2 x$；另一方面由初等不等式 $\ln(1/x) \le 1/x - 1$（即 $-x\ln x \le 1 - x$，等价于 $\ln t \le t - 1$ 对 $t = 1/x > 1$），有 $-x\log_2 x = \frac{-x\ln x}{\ln 2} \le \frac{1-x}{\ln 2}$，乘以 $v$ 即得 $-K_2(x, y) \le \frac{v(1-x)}{\ln 2}$。

  **第 2 步（全纯解析覆盖全部边界带 $\{0 < x \le y < 1\} \setminus [\varepsilon_{42}, 1 - \varepsilon_{42}]^2$，$\varepsilon_{42} = \frac{1}{10000}$）**：  
  注意到 $\{0 < x \le y < 1\} \setminus [\frac{1}{10000}, \frac{9999}{10000}]^2$ 被如下三个重叠区域完全覆盖（覆盖关系核验：若 $(x, y) \notin [10^{-4}, 1 - 10^{-4}]^2$ 且 $0 < x \le y < 1$，则必有 $x < 10^{-4}$ 或 $y > 1 - 10^{-4}$；若 $y \ge 1 - 10^{-3}$ 则落入 B3；若 $y < 1 - 10^{-3}$ 则必有 $x < 10^{-4}$，此时按 $y \le 10^{-3}$ 或 $y \in (10^{-3}, 1-10^{-3})$ 分别落入 B1 或 B2）：

  - **区域 B1**（$0 < x \le 10^{-4}$，$x \le y \le 10^{-3}$）：  
    因 $x \le y \le 10^{-3}$，有 $y \le r_{\theta_{42}}(x, y) \le s = x + y - xy < 2 \times 10^{-3} < \frac{1}{2}$。因 $h$ 在 $[0, 1/2]$ 上单调递增，且对任意 $z \in (0, 1)$ 有 $h(z) = z\log_2(1/z) + (1-z)\log_2(1/(1-z)) > z\log_2(1/z)$，故
    $$h(r_{\theta_{42}}(x, y)) \ge h(y) > y\log_2\!\left(\frac{1}{y}\right) \ge y\log_2(1000).$$
    结合估计 (A)（$K_2(x, y) \ge -(x + y) \ge -2y$）：
    $$F_{42}(x, y) > y\Big[(1 - \lambda_{42})\log_2(1000) - 2\lambda_{42}\Big].$$
    直接计算方括号内精确常数：
    $$(1 - \lambda_{42})\log_2(1000) - 2\lambda_{42} = \frac{117114741}{617114741}\log_2(1000) - \frac{1000000000}{617114741} \approx +0.27084144 > 0.$$
    （可用初等有理界 $\log_2(1000) > 9.96 > \frac{249}{25}$ 一行验证：$\frac{117114741}{617114741}\cdot\frac{249}{25} - \frac{1000000000}{617114741} > 0.269 > 0$。）故在 B1 上 $F_{42}(x, y) > 0$。

  - **区域 B2**（$0 < x \le 10^{-4}$，$10^{-3} \le y \le 1 - 10^{-3}$）：  
    在此区域上，$r_{\theta_{42}}(x, y) \ge y \ge 10^{-3}$，且
    $$1 - r_{\theta_{42}}(x, y) \ge 1 - s = (1-x)(1-y) \ge \left(1 - 10^{-4}\right) \cdot 10^{-3} = \frac{9999}{10000000}.$$
    由 $h$ 的凹性与对称性，对一切 $z \in [10^{-3}, 1 - \frac{9999}{10^7}]$ 有 $h(z) \ge \min\!\big(h(10^{-3}),\, h(\frac{9999}{10^7})\big) = h\!\left(\frac{9999}{10^7}\right)$。同时由估计 (B) 与 $t \mapsto -t\log_2 t$ 在 $(0, 1/e]$ 上递增，有
    $$-K_2(x, y) \le -x\log_2 x \le 10^{-4} \log_2(10^4).$$
    因此：
    $$F_{42}(x, y) \ge (1 - \lambda_{42})\, h\!\left(\frac{9999}{10^7}\right) - \lambda_{42}\cdot 10^{-4}\log_2(10^4) \approx +0.00108815 > 0.$$
    故在 B2 上 $F_{42}(x, y) > 0$。

  - **区域 B3**（$0 < x \le y < 1$，$y \ge 1 - 10^{-3}$，即 $v = 1 - y \le 10^{-3}$）：  
    因为 $x \le y$，有 $\max(x, y) = y = 1 - v$，所以
    $$1 - r_{\theta_{42}}(x, y) = \theta_{42} v + (1 - \theta_{42}) u v = v\big(\theta_{42} + (1 - \theta_{42})(1 - x)\big).$$
    由此立得上下双界：
    $$(1 - \theta_{42})\, v(1 - x) \;\le\; 1 - r_{\theta_{42}}(x, y) \;\le\; v \;\le\; 10^{-3}.$$
    再由 $h(z) = h(1-z) > (1-z)\log_2\frac{1}{1-z}$（对 $z \in (0, 1)$）：
    $$h(r_{\theta_{42}}(x, y)) > \big(1 - r_{\theta_{42}}(x, y)\big)\log_2\frac{1}{1 - r_{\theta_{42}}(x, y)} \ge (1 - \theta_{42})\, v(1 - x)\, \log_2(1000).$$
    结合估计 (B) 中的 $-K_2(x, y) \le \frac{v(1-x)}{\ln 2}$，提公因子 $v(1-x) > 0$ 得：
    $$F_{42}(x, y) > v(1 - x)\left[(1 - \lambda_{42})(1 - \theta_{42})\log_2(1000) - \frac{\lambda_{42}}{\ln 2}\right].$$
    直接计算方括号内精确常数：
    $$(1 - \lambda_{42})(1 - \theta_{42})\log_2(1000) - \frac{\lambda_{42}}{\ln 2} \approx 1.690724 - 1.168904 = +0.5218196 > 0.$$
    故在 B3 上 $F_{42}(x, y) > 0$。

  **第 3 步（内部区域 $[\frac{1}{10000}, \frac{9999}{10000}]^2 \cap \{x \le y\}$ 的区间算术验证）**：  
  - **被验证的精确函数不等式**：
    $$\forall (x, y) \in \left[\frac{1}{10000},\, \frac{9999}{10000}\right]^2 \text{ 且 } x \le y, \qquad F_{42}(x, y) = \lambda_{42}\, K_2(x, y) + (1 - \lambda_{42})\, h\big(r_{\theta_{42}}(x, y)\big) > 0.$$
  - **与 `certify_thm42_fast.py` 的精确核对**：核查 `certify_thm42_fast.py` 源码第 66–97 行与 115–190 行可知，脚本设定 `theta = 0.10604564474`、`c_target = 0.382885259`、`lam = 1.0 / (2.0 * (1.0 - c_target))`，以 `eval_boxes` 对精确函数 `lam * K2(x, y) + (1 - lam) * h(r_theta(x, y))`（**正是上述 $F_{42}(x, y)$ 本身，而非任何变体**）在 $[\frac{1}{10000}, \frac{9999}{10000}]^2 \cap \{x \le y\}$ 上执行中心形式（midpoint $+$ 梯度盒子界）自适应二分：共细分 $36{,}718$ 个盒子，全部盒子通过向外 4–16 ULP 舍入验证，全区域最小下界为 $\min F_{42,\mathrm{lo}} = +9.841 \times 10^{-12} > 0$。在 Lean 4 形式化中，此有限区域验证将由 Arb 严格区间算术替换。

  综合第 0、2、3 步，对一切 $(x, y) \in [0, 1]^2$ 均有 $F_{42}(x, y) \ge 0$。$\square$

---

### 1.5 定理 42 的陈述与完整证明

- **依赖**：引理 L1.1（NSD 核）、引理 L1.2（Loewner 单调性）、引理 L1.3（耦合基本熵不等式）、引理 L1.4（$F_{42} \ge 0$）。
- **精确陈述（定理 42）**：设 $\mathcal{G} \subseteq \{0, 1\}^m$ 为任意有限非空并闭集族（$m \ge 1$），$Y = (Y_1, \dots, Y_m) \sim \mathrm{Unif}(\mathcal{G})$，$(s_1, \dots, s_m)$ 为 $[m]$ 的任意排列。记 $p_{s_j} := \mathbb{P}[Y_{s_j} = 1]$，$H_j := H(Y_{s_j} \mid Y_{s_{<j}})$。则有
  $$\sum_{j=1}^{m} p_{s_j}\, H(Y_{s_j} \mid Y_{s_{<j}}) \;\ge\; c_{42}\, H(Y), \qquad c_{42} = \frac{382885259}{1000000000}.$$

- **完整证明**：
  若 $|\mathcal{G}| = 1$，则 $H(Y) = 0$ 且所有 $H_j = 0$，不等式化为 $0 \ge 0$，平凡成立。下设 $|\mathcal{G}| \ge 2$，无妨重标号使 $(s_1, \dots, s_m) = (1, \dots, m)$。

  1. 对 $\mathcal{G}$ 分别应用引理 L1.3 于 $\theta = 0$（独立 2 副本）和 $\theta = \theta_{42}$（因果混合耦合 $\mathrm{mix}(\theta_{42})$），得：
     $$H(Y) \ge \sum_{j=1}^{m} \left[ 2(1 - p_j) H_j + \iint_{[0,1]^2} K_2(x, y)\, d(\mu_j \otimes \mu_j)(x, y) \right],$$
     $$H(Y) \ge \sum_{j=1}^{m} \iint_{[0,1]^2} h\big(r_{\theta_{42}}(x, y)\big)\, dJ_{\theta_{42}, j}(x, y).$$
  2. 将第一式乘以 $\lambda_{42} \in (0, 1)$、第二式乘以 $1 - \lambda_{42} \in (0, 1)$ 后相加（凸组合）：
     $$H(Y) \ge 2\lambda_{42}\sum_{j=1}^{m} (1 - p_j) H_j + \sum_{j=1}^{m} \left[ \lambda_{42}\iint_{[0,1]^2} K_2\, d(\mu_j \otimes \mu_j) + (1 - \lambda_{42})\iint_{[0,1]^2} h(r_{\theta_{42}})\, dJ_{\theta_{42}, j} \right].$$
  3. 对每个 $j \in \{1, \dots, m\}$：由引理 L1.2 得 $J_{\theta_{42}, j} \succeq \mu_j \otimes \mu_j$，再由引理 L1.1 第 (2) 条得
     $$\iint_{[0,1]^2} K_2(x, y)\, d(\mu_j \otimes \mu_j)(x, y) \;\ge\; \iint_{[0,1]^2} K_2(x, y)\, dJ_{\theta_{42}, j}(x, y).$$
  4. 因为 $\lambda_{42} > 0$，将上式代入第 2 步的括号项中，可将两项积分合并至同一概率测度 $J_{\theta_{42}, j}$ 下：
     $$\begin{aligned}
     &\lambda_{42}\iint_{[0,1]^2} K_2\, d(\mu_j \otimes \mu_j) + (1 - \lambda_{42})\iint_{[0,1]^2} h(r_{\theta_{42}})\, dJ_{\theta_{42}, j} \\
     &\quad \ge \iint_{[0,1]^2} \Big[\lambda_{42}\, K_2(x, y) + (1 - \lambda_{42})\, h\big(r_{\theta_{42}}(x, y)\big)\Big]\, dJ_{\theta_{42}, j}(x, y) \\
     &\quad = \iint_{[0,1]^2} F_{42}(x, y)\, dJ_{\theta_{42}, j}(x, y) \;\ge\; 0,
     \end{aligned}$$
     最后一步使用了引理 L1.4（$F_{42} \ge 0$ 处处成立）与 $J_{\theta_{42}, j}$ 为非负概率测度。
  5. 代回第 2 步并展开 $\lambda_{42} = \frac{1}{2(1 - c_{42})}$，再用链式法则 $\sum_{j=1}^{m} H_j = H(Y)$：
     $$H(Y) \ge 2\lambda_{42} \sum_{j=1}^{m} (1 - p_j) H_j = \frac{1}{1 - c_{42}}\left(H(Y) - \sum_{j=1}^{m} p_j H_j\right).$$
     两边同乘以 $1 - c_{42} > 0$ 并移项即得：
     $$\sum_{j=1}^{m} p_j H_j \ge c_{42}\, H(Y). \qquad \square$$

---

### 1.6 与 Moffat $c^{**}$ 及 Costa–Sadhu 常数的精确关系

1. **与 Moffat $c^{**} \approx 0.382885260$ 的关系**：  
   在 $F_{42}(x, y) \ge 0$ 中令 $x = y \in (0, 1)$（对角线极限），注意到 $r_\theta(x, x) = \theta x + (1 - \theta)(2x - x^2)$。对角线约束 $\inf_{x \in (0,1)} \big[\lambda K_2(x, x) + (1 - \lambda) h(r_\theta(x, x))\big] \ge 0$ 等价于
   $$c(\theta) := 1 - \frac{1}{2}\left(1 + \sup_{x \in (0, 1)} \frac{-K_2(x, x)}{h(r_\theta(x, x))}\right).$$
   在 $\theta = \theta_{42} = 0.10604564474$ 处，对角线精确极值为 $c_{\mathrm{diag}}^* = 0.382885259966819\dots$（四舍五入至 9 位小数即 Moffat 的 $c^{**} = 0.382885260$）。因为区间验证需要严格正余量，定理 42 取 $c_{42} = \frac{382885259}{10^9}$，比 $c_{\mathrm{diag}}^*$ 低约 $9.67 \times 10^{-10}$；同时本证明通过引理 L1.1 $+$ L1.2 实现了**非对角线 $(x, y) \in [0, 1]^2$ 的完整非对称闭环**，使 $c_{42}$ 成为无条件全维度定理而非仅限对称点估计。
2. **与 Costa–Sadhu 常数（$0.3828852549\dots$）的关系**：  
   定理 42 在数值上略微**改进**了 Costa–Sadhu 的 $0.3828852549\dots$（约 $+4.1 \times 10^{-9}$）；更关键的结构贡献在于，定理 42 直接证明的是**逐位条件熵加权形式** $\sum_j p_{s_j} H(Y_{s_j} \mid Y_{s_{<j}}) \ge c_{42} H(Y)$（而不只是 $\max_j p_j \ge c_{42}$），且对任意条件化子族 $\mathcal{F}_a$（固定前缀 $A_S = a$ 后的纤维仍是并闭族）均适用——这正是定理 47 推出 $q_k$ 耦合下界的必备引擎。

---

## 2. 请求 2：四张“连续证书”到底在证什么

### 2.1 左平方根分段基函数 $e_{\mathrm{lin}}, e_{\mathrm{psd}}$ 的精确定义

从 `cp19_clean_certs_0383180.npz`（键 `g`）读出 $K = 45$ 个精确有理网格节点 $0 = g_0 < g_1 < \dots < g_{44} = 1$：
$$\begin{aligned}
(g_0, \dots, g_{14}) &= \Big(0,\; \tfrac{1}{500},\; \tfrac{1}{100},\; \tfrac{3}{100},\; \tfrac{3}{50},\; \tfrac{9}{100},\; \tfrac{23}{200},\; \tfrac{29}{200},\; \tfrac{9}{50},\; \tfrac{43}{200},\; \tfrac{49}{200},\; \tfrac{27}{100},\; \tfrac{143}{500},\; \tfrac{587}{2000},\; \tfrac{301}{1000}\Big), \\
(g_{15}, \dots, g_{29}) &= \Big(\tfrac{617}{2000},\; \tfrac{79}{250},\; \tfrac{647}{2000},\; \tfrac{331}{1000},\; \tfrac{83}{250},\; \tfrac{677}{2000},\; \tfrac{173}{500},\; \tfrac{707}{2000},\; \tfrac{361}{1000},\; \tfrac{737}{2000},\; \tfrac{47}{125},\; \tfrac{767}{2000},\; \tfrac{391}{1000},\; \tfrac{797}{2000},\; \tfrac{203}{500}\Big), \\
(g_{30}, \dots, g_{44}) &= \Big(\tfrac{52}{125},\; \tfrac{87}{200},\; \tfrac{23}{50},\; \tfrac{1}{2},\; \tfrac{27}{50},\; \tfrac{3}{5},\; \tfrac{17}{25},\; \tfrac{19}{25},\; \tfrac{21}{25},\; \tfrac{9}{10},\; \tfrac{19}{20},\; \tfrac{49}{50},\; \tfrac{199}{200},\; \tfrac{999}{1000},\; 1\Big).
\end{aligned}$$
注意关键节点：$g_1 = \frac{1}{500}$，$g_{19} = t_0 = \frac{83}{250}$，$g_{32} = \frac{23}{50} = 0.46$，$g_{33} = \frac{1}{2}$，$g_{34} = \frac{27}{50} = 0.54$，$g_{43} = \frac{999}{1000}$。

对任意 $x \in [g_i, g_{i+1}]$（$0 \le i \le 43$），定义两个连续基向量映射 $e_{\mathrm{lin}}, e_{\mathrm{psd}} : [0, 1] \to \mathbb{R}_{\ge 0}^{45}$：
1. **区间插值坐标 $t_{\mathrm{lin}}(x) \in [0, 1]$**：
   - 若 $i \in \{32, 33\}$（即 $x \in [\frac{23}{50}, \frac{27}{50}]$，含 $1/2$ 处 $h'(1/2) = 0$ 的驻点）：
     $$t_{\mathrm{lin}}(x) := \frac{x - g_i}{g_{i+1} - g_i};$$
   - 若 $i \notin \{32, 33\}$（此时 $h$ 在 $[g_i, g_{i+1}]$ 上严格单调，故 $h(g_{i+1}) \ne h(g_i)$）：
     $$t_{\mathrm{lin}}(x) := \frac{h(x) - h(g_i)}{h(g_{i+1}) - h(g_i)}.$$
   定义 $e_{\mathrm{lin}}(x)$ 仅在第 $i, i+1$ 分量非零：
   $$\big(e_{\mathrm{lin}}(x)\big)_i := 1 - t_{\mathrm{lin}}(x), \qquad \big(e_{\mathrm{lin}}(x)\big)_{i+1} := t_{\mathrm{lin}}(x).$$
   显然 $e_{\mathrm{lin}}(x) \ge 0$ 且 $\sum_{j=0}^{44} (e_{\mathrm{lin}}(x))_j = 1$。
2. **左平方根基向量 $e_{\mathrm{psd}}(x)$**：
   - 在最左子区间 $x \in [0, g_1]$（即 $i = 0$）上，为精确匹配 $x \to 0^+$ 时 $h(x) \sim x\log_2(1/x)$ 的奇异导数，改用平方根插值坐标
     $$t_{\mathrm{psd}}(x) := \sqrt{\frac{h(x)}{h(g_1)}} \in [0, 1], \qquad \big(e_{\mathrm{psd}}(x)\big)_0 := 1 - t_{\mathrm{psd}}(x), \quad \big(e_{\mathrm{psd}}(x)\big)_1 := t_{\mathrm{psd}}(x);$$
   - 在其余所有区间 $x \in [g_1, 1]$ 上，令 $e_{\mathrm{psd}}(x) := e_{\mathrm{lin}}(x)$。

> **为什么使用左平方根基 $e_{\mathrm{psd}}$？** 当 $x, y \in [0, g_1]$ 时，若 $(P_r)_{0, \cdot} = 0$，则 $P_r(x, y) := e_{\mathrm{psd}}(x)^\top P_r e_{\mathrm{psd}}(y) = (P_r)_{1,1}\, t_{\mathrm{psd}}(x) t_{\mathrm{psd}}(y) = \frac{(P_r)_{1,1}}{h(g_1)}\sqrt{h(x)h(y)}$，其量级与 $R_\theta(x, y) \approx (1-\theta) h(x) + h(y)$ 同阶（线性于 $h$），避免 $h(x)^2$ 退化为零而导致 $G_{1,r}, G_{2,r}$ 在原点附近失效。

---

### 2.2 四张连续证书所验证的精确函数不等式

对每张证书 $r \in \{\mathrm{Lfl},\, \mathrm{cs},\, \mathrm{gt},\, \mathrm{chi}\}$，数据文件 `cp19_clean_certs_0383180.npz` 提供如下有限维证人（Lean 形式化中可整体有理化，记为有理矩阵/向量）：
- 对称矩阵 $P_r, S_r \in \mathbb{R}^{45 \times 45}$，要求 $P_r \succeq 0$ 且 $S_r \succeq 0$；
- 自由向量 $\phi_r \in \mathbb{R}^{45}$（无符号限制）；
- 非负向量 $w_r \in \mathbb{R}_{\ge 0}^{45}$；
- 对 $r \in \{\mathrm{gt}, \mathrm{chi}\}$，额外提供非负向量 $v_r \in \mathbb{R}_{\ge 0}^{45}$（对 $r \in \{\mathrm{Lfl}, \mathrm{cs}\}$ 记 $v_r \equiv 0$）。

由上述证人定义 $[0,1]$ 上的一元函数与 $[0,1]^2$ 上的对称二元函数：
$$\phi_r(x) := \phi_r^\top e_{\mathrm{lin}}(x), \qquad w_r(x) := w_r^\top e_{\mathrm{lin}}(x) \ge 0, \qquad v_r(x) := v_r^\top e_{\mathrm{lin}}(x) \ge 0,$$
$$P_r(x, y) := e_{\mathrm{psd}}(x)^\top P_r\, e_{\mathrm{psd}}(y), \qquad S_r(x, y) := e_{\mathrm{psd}}(x)^\top S_r\, e_{\mathrm{psd}}(y).$$
再定义每张证书共享的两组基础对称函数（参数固定为第 0.2 节精确有理数 $\lambda = \frac{209}{250},\; \theta = \frac{4}{25},\; p_{\lim} = \frac{19159}{50000},\; t_0 = \frac{83}{250},\; \delta = \frac{3}{10},\; H_c = \frac{21}{25}$）：
$$G_{1, r}(x, y) := R_\theta(x, y) - P_r(x, y) - \phi_r(x) - \phi_r(y),$$
$$\begin{aligned}
Q_r(x, y) &:= \lambda\, R_0(x, y) + (1 - \lambda)\big(P_r(x, y) + \phi_r(x) + \phi_r(y)\big) - \frac{h(x) + h(y)}{2} \\
&\quad - S_r(x, y) - (p_{\lim} - x)\, w_r(y) - (p_{\lim} - y)\, w_r(x).
\end{aligned}$$

则四张连续证书（`verify_cp19_part1_continuum.py` 第 110–752 行逐项核对）分别验证了以下**精确定义在 $(x, y) \in [0, 1]^2$ 上的 8 条普通函数不等式**（加 PSD 约束 $P_r \succeq 0, S_r \succeq 0$ 及非负约束 $w_r \ge 0, v_r \ge 0$）：

1. **证书 1（`Lfl`，全局负损耗下界，$L_{\mathrm{fl}} = \frac{33083}{50000000}$）**：对一切 $(x, y) \in [0, 1]^2$，
   $$G_{1, \mathrm{Lfl}}(x, y) \ge 0,$$
   $$G_{2, \mathrm{Lfl}}(x, y) := Q_{\mathrm{Lfl}}(x, y) + L_{\mathrm{fl}}\cdot \frac{h(x) + h(y)}{2} \ge 0.$$
   *常数角色*：$L_{\mathrm{fl}} = \frac{33083}{50000000}$ 给出了单步耦合盈余 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta)$ 相对于 $H(\mu)$ 的**最坏全局负损耗系数**（即使完全不借助其他信息，每步损耗至多 $-L_{\mathrm{fl}} H(\mu)$）。

2. **证书 2（`cs`，大坐标盈余，$L_{\mathrm{fl}} = \frac{33083}{50000000}$，$c_s = \frac{94691}{2000000}$）**：对一切 $(x, y) \in [0, 1]^2$，
   $$G_{1, \mathrm{cs}}(x, y) \ge 0,$$
   $$G_{2, \mathrm{cs}}(x, y) := Q_{\mathrm{cs}}(x, y) + L_{\mathrm{fl}}\cdot \frac{h(x) + h(y)}{2} - c_s\cdot \frac{\psi_{t_0}(x) + \psi_{t_0}(y)}{2} \ge 0,$$
   其中 $\psi_{t_0}(t) = (t - t_0)_+\, h(t)$。  
   *常数角色*：$c_s = \frac{94691}{2000000}$ 量化了当条件概率 $x > t_0 = \frac{83}{250}$ 时，每单位大坐标铰链量 $\Psi_{t_0}(\mu)$ 在基础损耗 $-L_{\mathrm{fl}} H(\mu)$ 之上所额外贡献的**正耦合盈余**。

3. **证书 3（`gt`，低熵尾步正增益，$g_t = \frac{152303}{10000000}$）**：对一切 $(x, y) \in [0, 1]^2$，
   $$G_{1, \mathrm{gt}}(x, y) \ge 0,$$
   $$G_{2, \mathrm{gt}}(x, y) := Q_{\mathrm{gt}}(x, y) - g_t\cdot \frac{h(x) + h(y)}{2} - \big(\delta - h(x)\big) v_{\mathrm{gt}}(y) - \big(\delta - h(y)\big) v_{\mathrm{gt}}(x) \ge 0.$$
   *常数角色*：$g_t = \frac{152303}{10000000}$ 量化了当某一步满足低熵条件 $H(\mu) \le \delta = \frac{3}{10}$（特别适用于贪心截断后的全体尾步 $\bar T$）时，该步不仅无损耗，反而产生严格正盈余 $+g_t H(\mu)$。

4. **证书 4（`chi84`，高熵步正增益，$L_{\mathrm{fl}} = \frac{33083}{50000000}$，$\chi_{84} = \frac{36061}{2000000}$）**：对一切 $(x, y) \in [0, 1]^2$，
   $$G_{1, \mathrm{chi}}(x, y) \ge 0,$$
   $$G_{2, \mathrm{chi}}(x, y) := Q_{\mathrm{chi}}(x, y) + L_{\mathrm{fl}}\cdot \frac{h(x) + h(y)}{2} - \chi_{84}\left(\frac{h(x) + h(y)}{2} - H_c\right) - \big(h(x) - H_c\big) v_{\mathrm{chi}}(y) - \big(h(y) - H_c\big) v_{\mathrm{chi}}(x) \ge 0.$$
   *常数角色*：$\chi_{84} = \frac{36061}{2000000}$ 量化了当某一步熵较高 $H(\mu) \ge H_c = \frac{21}{25}$ 时，该步在基础损耗 $-L_{\mathrm{fl}} H(\mu)$ 之上，按超出量 $H(\mu) - H_c$ 获得的**正耦合盈余** $+\chi_{84}(H(\mu) - H_c)$。

> **代码审计注记（`cp19_cert_engine.py` 第 80 行 vs `verify_cp19_part1_continuum.py`）**：  
> 审读发现 `cp19_cert_engine.py` 第 80 行的启发式网格初筛辅助函数中，`gt` 分支有一处笔误将 `(delta - hy) * vx` 错写为 `(delta - hx) * vx`；但真正承担严格验证的 `verify_cp19_part1_continuum.py` 第 739–744 行及全部角区/边带解析函数均验证上述**精确对称的 $G_{2, \mathrm{gt}}(x, y) \ge 0$**，且全部 4 张证书已在 `verify_cp19_part1_continuum.py` 中通过（含 Gershgorin 严格 PSD 认证与所有角区/边带/内部盒子的向外舍入验证）。Lean/Arb 形式化只需直接验证本节列出的 8 条精确函数不等式与 8 个矩阵的 $P_r, S_r \succeq 0$。

---

### 2.3 引理 L2.1（RLT–余正定提升引理：从 $[0,1]^2$ 点态不等式到任意单步耦合盈余下界）

- **依赖**：仅依赖基础测度积分性质、Fubini 定理、PSD 矩阵定义与第 2.2 节的 4 张连续证书。
- **定义**：对任意 $[0, 1]$ 上有限支集概率测度 $\mu$ 与 $[0, 1]^2$ 上以 $\mu$ 为两边缘分布的对称概率测度 $J_\theta$，定义单步耦合盈余泛函：
  $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) := \lambda \iint_{[0,1]^2} R_0(x, y)\, d(\mu \otimes \mu)(x, y) + (1 - \lambda)\iint_{[0,1]^2} R_\theta(x, y)\, dJ_\theta(x, y) - H(\mu).$$
- **精确陈述（引理 L2.1）**：假设第 2.2 节的四张连续证书全部成立（即对每个 $r \in \{\mathrm{Lfl}, \mathrm{cs}, \mathrm{gt}, \mathrm{chi}\}$ 有 $P_r \succeq 0$，$S_r \succeq 0$，$w_r \ge 0$，$v_r \ge 0$，且 $G_{1,r} \ge 0$、$G_{2,r} \ge 0$ 在 $[0, 1]^2$ 上处处成立）。  
  设 $\mu$ 为 $[0, 1]$ 上任意有限支集概率测度，满足均值约束 $\int_0^1 x\, d\mu(x) \le p_{\lim}$；设 $J_\theta$ 为 $[0, 1]^2$ 上任意以 $\mu$ 为两边缘分布的对称概率测度，满足 Loewner 序条件 $J_\theta \succeq \mu \otimes \mu$。则以下五条不等式同时成立：
  - **(B1) 全局负损耗界**（对一切满足 $\int x\, d\mu \le p_{\lim}$ 的 $\mu$）：
    $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \;\ge\; -L_{\mathrm{fl}}\, H(\mu).$$
  - **(B2) 大坐标盈余界**（对一切满足 $\int x\, d\mu \le p_{\lim}$ 的 $\mu$）：
    $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \;\ge\; -L_{\mathrm{fl}}\, H(\mu) + c_s\, \Psi_{t_0}(\mu).$$
  - **(B3) 低熵正增益界**（若额外满足 $H(\mu) \le \delta$）：
    $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \;\ge\; g_t\, H(\mu).$$
  - **(B4) 高熵正增益界**（若额外满足 $H(\mu) \ge H_c$）：
    $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \;\ge\; -L_{\mathrm{fl}}\, H(\mu) + \chi_{84}\big(H(\mu) - H_c\big).$$
  - **(B1+4) 统一截断高熵界**（**对一切满足 $\int x\, d\mu \le p_{\lim}$ 的 $\mu$，无论 $H(\mu)$ 落于 $[0, \delta]$、$(\delta, H_c)$ 还是 $[H_c, 1]$**）：
    $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \;\ge\; -L_{\mathrm{fl}}\, H(\mu) + \chi_{84}\big(H(\mu) - H_c\big)_+.$$

- **完整证明**：
  先对任意 $r \in \{\mathrm{Lfl}, \mathrm{cs}, \mathrm{gt}, \mathrm{chi}\}$ 建立统一核心下界：
  $$\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \;\ge\; \iint_{[0,1]^2} Q_r(x, y)\, d(\mu \otimes \mu)(x, y). \tag{$\star$}$$
  **证明 ($\star$)**：
  1. **用 $G_{1, r} \ge 0$ 放缩 $J_\theta$ 积分**：因 $J_\theta$ 为非负测度且 $G_{1, r} \ge 0$ 处处成立，
     $$\iint_{[0,1]^2} R_\theta(x, y)\, dJ_\theta(x, y) \ge \iint_{[0,1]^2} \big(P_r(x, y) + \phi_r(x) + \phi_r(y)\big)\, dJ_\theta(x, y).$$
  2. **用 $P_r \succeq 0$ 与 $J_\theta \succeq \mu \otimes \mu$ 将 $J_\theta$ 降回 $\mu \otimes \mu$**：  
     因对称矩阵 $P_r \in \mathbb{R}^{45 \times 45}$ 半正定，按谱分解写作 $P_r = \sum_{\ell=1}^{45} \lambda_\ell q_\ell q_\ell^\top$，其中 $\lambda_\ell \ge 0$，$q_\ell \in \mathbb{R}^{45}$。令 $\varphi_\ell(x) := q_\ell^\top e_{\mathrm{psd}}(x)$，则 $P_r(x, y) = \sum_{\ell=1}^{45} \lambda_\ell \varphi_\ell(x) \varphi_\ell(y)$。由假设 $J_\theta \succeq \mu \otimes \mu$ 与 $\lambda_\ell \ge 0$，逐项相加得：
     $$\iint_{[0,1]^2} P_r(x, y)\, dJ_\theta(x, y) = \sum_{\ell=1}^{45} \lambda_\ell \iint_{[0,1]^2} \varphi_\ell(x)\varphi_\ell(y)\, dJ_\theta(x, y) \ge \sum_{\ell=1}^{45} \lambda_\ell \iint_{[0,1]^2} \varphi_\ell(x)\varphi_\ell(y)\, d(\mu \otimes \mu)(x, y) = \iint_{[0,1]^2} P_r(x, y)\, d(\mu \otimes \mu)(x, y).$$
     又因 $J_\theta$ 与 $\mu \otimes \mu$ 具有完全相同的两个边缘分布 $\mu$，对自由函数 $\phi_r$ 有精确等式：
     $$\iint_{[0,1]^2} \big(\phi_r(x) + \phi_r(y)\big)\, dJ_\theta(x, y) = 2\int_0^1 \phi_r(x)\, d\mu(x) = \iint_{[0,1]^2} \big(\phi_r(x) + \phi_r(y)\big)\, d(\mu \otimes \mu)(x, y).$$
     （这也正是 $\phi_r$ 无需符号限制的原因。）
  3. **用 $S_r \succeq 0$ 与 $w_r \ge 0$（RLT 乘子）消去负项**：  
     令 $\bar{e}_{\mathrm{psd}} := \int_0^1 e_{\mathrm{psd}}(x)\, d\mu(x) \in \mathbb{R}^{45}$。由 Fubini 定理与 $S_r \succeq 0$：
     $$\iint_{[0,1]^2} S_r(x, y)\, d(\mu \otimes \mu)(x, y) = \bar{e}_{\mathrm{psd}}^\top S_r\, \bar{e}_{\mathrm{psd}} \ge 0.$$
     由假设 $\int_0^1 (p_{\lim} - x)\, d\mu(x) = p_{\lim} - \int_0^1 x\, d\mu(x) \ge 0$，且 $w_r(y) = w_r^\top e_{\mathrm{lin}}(y) \ge 0$ 处处成立（因 $w_r \ge 0$ 且 $e_{\mathrm{lin}}(y) \ge 0$），再由 Fubini 定理：
     $$\iint_{[0,1]^2} \big[(p_{\lim} - x) w_r(y) + (p_{\lim} - y) w_r(x)\big]\, d(\mu \otimes \mu)(x, y) = 2\left(p_{\lim} - \int_0^1 x\, d\mu(x)\right)\left(\int_0^1 w_r(y)\, d\mu(y)\right) \ge 0.$$
  4. 将第 1–3 步合并，注意到 $\iint \frac{h(x)+h(y)}{2}\, d(\mu \otimes \mu) = H(\mu)$ 与 $1 - \lambda > 0$，得：
     $$\begin{aligned}
     \mathcal{E}_{\lambda, \theta}(\mu, J_\theta)
     &\ge \iint_{[0,1]^2} \left[\lambda R_0(x, y) + (1 - \lambda)\big(P_r(x, y) + \phi_r(x) + \phi_r(y)\big) - \frac{h(x) + h(y)}{2}\right] d(\mu \otimes \mu)(x, y) \\
     &\ge \iint_{[0,1]^2} Q_r(x, y)\, d(\mu \otimes \mu)(x, y),
     \end{aligned}$$
     即 ($\star$) 证毕。

  现在由 ($\star$) 逐条推出 (B1)–(B1+4)：
  - **(B1)**：取 $r = \mathrm{Lfl}$。因 $G_{2, \mathrm{Lfl}} \ge 0$，有 $Q_{\mathrm{Lfl}}(x, y) \ge -L_{\mathrm{fl}} \frac{h(x) + h(y)}{2}$。对 $\mu \otimes \mu$ 积分并代入 ($\star$) 得 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \ge -L_{\mathrm{fl}} H(\mu)$。
  - **(B2)**：取 $r = \mathrm{cs}$。因 $G_{2, \mathrm{cs}} \ge 0$，有 $Q_{\mathrm{cs}}(x, y) \ge -L_{\mathrm{fl}} \frac{h(x)+h(y)}{2} + c_s \frac{\psi_{t_0}(x)+\psi_{t_0}(y)}{2}$。对 $\mu \otimes \mu$ 积分并代入 ($\star$) 得 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \ge -L_{\mathrm{fl}} H(\mu) + c_s \Psi_{t_0}(\mu)$。
  - **(B3)**：取 $r = \mathrm{gt}$ 并假设 $H(\mu) \le \delta$。因 $G_{2, \mathrm{gt}} \ge 0$，有
    $$Q_{\mathrm{gt}}(x, y) \ge g_t\frac{h(x)+h(y)}{2} + (\delta - h(x))v_{\mathrm{gt}}(y) + (\delta - h(y))v_{\mathrm{gt}}(x).$$
    对 $\mu \otimes \mu$ 积分，利用 Fubini 定理、$\delta - H(\mu) \ge 0$ 与 $v_{\mathrm{gt}}(y) \ge 0$：
    $$\iint_{[0,1]^2} \big[(\delta - h(x))v_{\mathrm{gt}}(y) + (\delta - h(y))v_{\mathrm{gt}}(x)\big]\, d(\mu \otimes \mu) = 2\big(\delta - H(\mu)\big)\int_0^1 v_{\mathrm{gt}}(y)\, d\mu(y) \ge 0.$$
    代入 ($\star$) 即得 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \ge g_t H(\mu)$。
  - **(B4)**：取 $r = \mathrm{chi}$ 并假设 $H(\mu) \ge H_c$。因 $G_{2, \mathrm{chi}} \ge 0$，有
    $$Q_{\mathrm{chi}}(x, y) \ge -L_{\mathrm{fl}}\frac{h(x)+h(y)}{2} + \chi_{84}\left(\frac{h(x)+h(y)}{2} - H_c\right) + (h(x) - H_c)v_{\mathrm{chi}}(y) + (h(y) - H_c)v_{\mathrm{chi}}(x).$$
    对 $\mu \otimes \mu$ 积分，利用 $H(\mu) - H_c \ge 0$ 与 $v_{\mathrm{chi}}(y) \ge 0$：
    $$\iint_{[0,1]^2} \big[(h(x) - H_c)v_{\mathrm{chi}}(y) + (h(y) - H_c)v_{\mathrm{chi}}(x)\big]\, d(\mu \otimes \mu) = 2\big(H(\mu) - H_c\big)\int_0^1 v_{\mathrm{chi}}(y)\, d\mu(y) \ge 0.$$
    代入 ($\star$) 即得 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \ge -L_{\mathrm{fl}} H(\mu) + \chi_{84}(H(\mu) - H_c)$。
  - **(B1+4)**（对**所有** $\mu$ 成立，直接处理中间区间 $(\delta, H_c)$）：按 $H(\mu)$ 与 $H_c$ 的大小分两种情形：
    - 若 $H(\mu) < H_c$（涵盖 $[0, \delta]$ 与 $(\delta, H_c)$），则 $(H(\mu) - H_c)_+ = 0$，由 (B1) 立得 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \ge -L_{\mathrm{fl}} H(\mu) = -L_{\mathrm{fl}} H(\mu) + \chi_{84}(H(\mu) - H_c)_+$；
    - 若 $H(\mu) \ge H_c$，则 $(H(\mu) - H_c)_+ = H(\mu) - H_c$，由 (B4) 立得 $\mathcal{E}_{\lambda, \theta}(\mu, J_\theta) \ge -L_{\mathrm{fl}} H(\mu) + \chi_{84}(H(\mu) - H_c)_+$。
    两种情形合并即证 (B1+4)。$\square$

---

## 3. 请求 3：`sumA`、`sumB` 与全部 LP 约束的严格推导

本节固定有限并闭集族 $\mathcal{F} \subseteq \{0, 1\}^n$（$|\mathcal{F}| \ge 2$），假设**全局上界假设**：
$$\forall i \in [n], \qquad p_i \le p_{\lim} = \frac{19159}{50000}. \tag{H-lim}$$
按 `Theorems_46_47_Complete_Proofs.md` 第 0 节，以阈值 $\delta = \frac{3}{10}$ 执行阈值贪心算法得到活跃宇宙 $T = \{j_1, \dots, j_N\}$ 与余集 $\bar T = [n] \setminus T$，且本节假设 $N := |T| \ge 1$（$N = 0$ 在第 4.2 节单独处理）。

### 3.1 真实熵变量定义与引理 L3.1（基本界、单调性、`delta` 与 `chi`）

回忆并补全 LP 中 $3N + 1$ 个真实非负变量的定义（与 `Theorems_46_47_Complete_Proofs.md` 记号完全一致）：
- 设 $\pi_T \sim \mathrm{Unif}(S_T)$ 为 $T$ 上的均匀随机排列，记 $\pi_T(\le k) := \{\pi_T(1), \dots, \pi_T(k)\}$（$\pi_T(\le 0) = \emptyset$），记第 $k+1$ 步（$k \in \{0, \dots, N-1\}$）的条件概率分布为 $\mu_{\pi_T, k} := \mathrm{Law}\big(\mathbb{P}[A_{\pi_T(k+1)} = 1 \mid A_{\pi_T(\le k)}]\big)$。
- 定义：
  $$h_k := \mathbb{E}_{\pi_T}\big[H(\mu_{\pi_T, k})\big] = \mathbb{E}_{\pi_T}\Big[H\big(A_{\pi_T(k+1)} \mid A_{\pi_T(\le k)}\big)\Big], \qquad k = 0, \dots, N-1,$$
  $$\bar h := \frac{1}{N}\sum_{k=0}^{N-1} h_k = \frac{1}{N} H(A_T), \qquad B := \frac{1}{N} H(A_{\bar T} \mid A_T),$$
  $$q_k := \mathbb{E}_{\pi_T}\big[\Psi_{t_0}(\mu_{\pi_T, k})\big] = \mathbb{E}_{\pi_T}\!\left[\int_0^1 (x - t_0)_+\, h(x)\, d\mu_{\pi_T, k}(x)\right], \qquad k = 0, \dots, N-1,$$
  $$r_k := (h_k - H_c)_+ = \max(h_k - H_c,\, 0), \qquad k = 0, \dots, N-1,$$
  $$\bar q := \frac{1}{N}\sum_{k=0}^{N-1} q_k, \qquad \bar r := \frac{1}{N}\sum_{k=0}^{N-1} r_k.$$
  （注：LP 中的辅助目标变量 $t$ 在真实可行解中取 $t := 0$。）

#### 引理 L3.1（变量有界性、`mono`、`delta` 与 `chi` 约束）

- **依赖**：Shannon 熵基本性质（非负性、条件化降熵、$h$ 在 $[0, 1/2]$ 单调递增）、贪心构造定义、假设 (H-lim)。
- **精确陈述**：在假设 (H-lim) 及 $N = |T| \ge 1$ 下，上述真实向量 $(h_0, \dots, h_{N-1}, q_0, \dots, q_{N-1}, r_0, \dots, r_{N-1}, B)$ 满足：
  1. **有界性**：对一切 $k \in \{0, \dots, N-1\}$，有
     $$0 \le h_k \le h(p_{\lim}) < H_{\max}^{\mathbb{Q}} := \frac{480129}{500000}, \qquad q_k \ge 0, \qquad r_k \ge 0, \qquad B \ge 0.$$
  2. **`mono`（递减性）**：对一切 $k \in \{0, \dots, N-2\}$，有 $h_{k+1} \le h_k$。
  3. **`delta`（均熵下界）**：$\bar h = \frac{1}{N}\sum_{k=0}^{N-1} h_k > \delta$（故 $\bar h \ge \delta$）。
  4. **`chi`（截断线性化）**：对一切 $k \in \{0, \dots, N-1\}$，有 $h_k - r_k \le H_c$。

- **完整证明**：
  1. **有界性**：非负性 $h_k, q_k, r_k, B \ge 0$ 由条件熵与被积函数 $(x-t_0)_+ h(x) \ge 0$ 非负立得。对 $h_k$ 的上界：对任意排列 $\pi_T$ 和步数 $k$，由条件化降熵，
     $$H\big(A_{\pi_T(k+1)} \mid A_{\pi_T(\le k)}\big) \le H\big(A_{\pi_T(k+1)}\big) = h(p_{\pi_T(k+1)}).$$
     由假设 (H-lim)，每个坐标 $i$ 满足 $0 \le p_i \le p_{\lim} = \frac{19159}{50000} < \frac{1}{2}$。因为 $h$ 在 $[0, 1/2]$ 上严格递增，故 $h(p_i) \le h(p_{\lim})$。对 $\pi_T$ 取期望即得 $h_k \le h(p_{\lim})$。数值上 $h\!\left(\frac{19159}{50000}\right) = 0.960257028550888\dots < \frac{480129}{500000} = 0.960258$（单点严格不等式，在 Lean 中由 Arb 直接验证）。
  2. **`mono`**：固定 $k \in \{0, \dots, N-2\}$。设 $\pi_T \sim \mathrm{Unif}(S_T)$，记前缀集 $R_k := \pi_T(\le k)$，以及随后的两个有序相异元素 $u := \pi_T(k+1)$、$v := \pi_T(k+2)$。按条件化降熵：
     $$H(A_v \mid A_{R_k \cup \{u\}}) \le H(A_v \mid A_{R_k}).$$
     对 $\pi_T$ 取期望：左侧即 $h_{k+1}$；右侧因在均匀随机排列中对换位置 $k+1$ 与 $k+2$ 不改变 $(R_k, u)$ 与 $(R_k, v)$ 的同分布性，故 $\mathbb{E}_{\pi_T}[H(A_v \mid A_{R_k})] = \mathbb{E}_{\pi_T}[H(A_u \mid A_{R_k})] = h_k$。因此 $h_{k+1} \le h_k$。
  3. **`delta`**：按贪心算法定义，活跃宇宙 $T = \{j_1, \dots, j_N\}$ 满足每一步 $H(A_{j_{s+1}} \mid A_{T_s}) > \delta$（$s = 0, \dots, N-1$）。由链式法则，
     $$\bar h = \frac{1}{N} H(A_T) = \frac{1}{N}\sum_{s=0}^{N-1} H(A_{j_{s+1}} \mid A_{T_s}) > \frac{1}{N}\cdot N\delta = \delta.$$
  4. **`chi`**：由定义 $r_k = \max(h_k - H_c, 0) \ge h_k - H_c$，移项即得 $h_k - r_k \le H_c$。$\square$

---

### 3.2 引理 L3.2（核心推导：`sumA` 与 `sumB` 两条约束的严格证明）

- **依赖**：引理 L1.2（定理 44）、引理 L1.3（耦合基本熵不等式）、引理 L2.1（四张连续证书的 RLT–余正定提升）、Jensen 不等式、假设 (H-lim) 与贪心停止条件。
- **精确陈述（引理 L3.2）**：在假设 (H-lim)、第 2.2 节四张连续证书全部成立且 $N = |T| \ge 1$ 的条件下，真实熵变量满足如下两条不等式（即 LP 中的 `sumA` 与 `sumB` 在 $t = 0$ 处成立）：
  $$\text{(`sumA`)} \qquad -L_{\mathrm{fl}}\, \bar h + c_s\, \bar q + g_t\, B \;\le\; 0,$$
  $$\text{(`sumB`)} \qquad -L_{\mathrm{fl}}\, \bar h + \chi_{84}\, \bar r + g_t\, B \;\le\; 0.$$

- **完整证明（从根部 $\lambda \cdot \mathrm{indep} + (1 - \lambda)\cdot \mathrm{mix}(\theta)$ 耦合一步步导出）**：

  **第 1 步（固定排列 $\sigma$ 上的根部耦合全局盈余非正性）**：  
  任取活跃宇宙 $T$ 的一个排列 $\pi_T \in S_T$，并固定余集 $\bar T = [n] \setminus T$ 的一个任意排列 $\sigma_{\bar T} = (\ell_1, \dots, \ell_M)$（其中 $M := |\bar T| = n - N \ge 0$）。拼接得到 $[n]$ 的完整坐标排列：
  $$\sigma := (\pi_T(1), \dots, \pi_T(N),\; \ell_1, \dots, \ell_M).$$
  沿排列 $\sigma$ 对并闭集族 $\mathcal{F}$ 分别施加独立 2 副本（$\theta = 0$）与因果混合耦合 $\mathrm{mix}(\theta)$（$\theta = \frac{4}{25}$）。由引理 L1.3，得：
  $$H(A) \ge \sum_{s=1}^{n} \iint_{[0,1]^2} R_0(x, y)\, d(\mu_{\sigma, s} \otimes \mu_{\sigma, s}),$$
  $$H(A) \ge \sum_{s=1}^{n} \iint_{[0,1]^2} R_\theta(x, y)\, dJ_{\theta, \sigma, s},$$
  其中 $\mu_{\sigma, s}$ 是第 $s$ 步条件概率 $X_{\sigma(s) \mid \sigma(<s)}$ 的分布，$J_{\theta, \sigma, s}$ 是 $\mathrm{mix}(\theta)$ 下该步前缀条件概率对的推前联合分布。  
  将第一式乘以 $\lambda = \frac{209}{250}$、第二式乘以 $1 - \lambda = \frac{41}{250}$ 后相加，再减去链式法则等式 $H(A) = \sum_{s=1}^{n} H(\mu_{\sigma, s})$，立刻得到**根部耦合总盈余非正恒等不等式**：
  $$0 \;\ge\; \sum_{s=1}^{n} \mathcal{E}_{\lambda, \theta}\big(\mu_{\sigma, s},\, J_{\theta, \sigma, s}\big) = \underbrace{\sum_{k=0}^{N-1} \mathcal{E}_{\lambda, \theta}\big(\mu_{\pi_T, k},\, J_{\theta, \sigma, k+1}\big)}_{\text{头部活跃步 } T} + \underbrace{\sum_{j=1}^{M} \mathcal{E}_{\lambda, \theta}\big(\mu_{\sigma, N+j},\, J_{\theta, \sigma, N+j}\big)}_{\text{尾部低熵步 } \bar T}. \tag{3.1}$$

  **第 2 步（逐一检验引理 L2.1 的适用前提）**：  
  对每一个步数 $s \in \{1, \dots, n\}$：
  1. **均值条件**：$\int_0^1 x\, d\mu_{\sigma, s}(x) = \mathbb{E}\big[\mathbb{P}[A_{\sigma(s)} = 1 \mid A_{\sigma(<s)}]\big] = p_{\sigma(s)} \le p_{\lim}$（由全期望公式与假设 (H-lim)）；
  2. **边缘条件与 Loewner 序条件**：$J_{\theta, \sigma, s}$ 是以 $\mu_{\sigma, s}$ 为两边缘的对称概率测度，且由引理 L1.2（定理 44）有 $J_{\theta, \sigma, s} \succeq \mu_{\sigma, s} \otimes \mu_{\sigma, s}$。

  因此，对所有 $s \in \{1, \dots, n\}$，引理 L2.1 的全部前提均严格满足！

  **第 3 步（尾部 $\bar T$ 全部使用证书 3 `gt`）**：  
  （若 $M = 0$，即 $\bar T = \emptyset$，则尾部和为 $0 = g_t N B$，下式自动以等号成立。）  
  若 $M \ge 1$，对每个尾部步数 $j \in \{1, \dots, M\}$，因为 $T \subseteq T \cup \{\ell_1, \dots, \ell_{j-1}\} = \sigma(< N+j)$，由条件化降熵及贪心算法在 $T$ 处停止的条件，有：
  $$H(\mu_{\sigma, N+j}) = H\big(A_{\ell_j} \mid A_T,\, A_{\ell_1, \dots, \ell_{j-1}}\big) \;\le\; H\big(A_{\ell_j} \mid A_T\big) \;\le\; \delta.$$
  因此每一步尾部均满足引理 L2.1 **(B3)**（证书 3 `gt`）的附加条件 $H(\mu_{\sigma, N+j}) \le \delta$！施加 (B3) 并对 $j = 1, \dots, M$ 求和，再利用条件熵链式法则：
  $$\sum_{j=1}^{M} \mathcal{E}_{\lambda, \theta}\big(\mu_{\sigma, N+j},\, J_{\theta, \sigma, N+j}\big) \;\ge\; g_t \sum_{j=1}^{M} H\big(A_{\ell_j} \mid A_T,\, A_{\ell_{<j}}\big) = g_t\, H(A_{\bar T} \mid A_T) = g_t\, N B. \tag{3.2}$$

  **第 4 步（头部 $T$ 施加证书 2 `cs` $\Longrightarrow$ 导出 `sumA`）**：  
  对每个头部步数 $k \in \{0, \dots, N-1\}$，对 $(\mu_{\pi_T, k}, J_{\theta, \sigma, k+1})$ 施加引理 L2.1 **(B2)**（证书 2 `cs`）：
  $$\mathcal{E}_{\lambda, \theta}\big(\mu_{\pi_T, k},\, J_{\theta, \sigma, k+1}\big) \;\ge\; -L_{\mathrm{fl}}\, H(\mu_{\pi_T, k}) + c_s\, \Psi_{t_0}(\mu_{\pi_T, k}).$$
  对 $k = 0, \dots, N-1$ 求和，并与 (3.2) 一同代入 (3.1)：
  $$0 \;\ge\; -L_{\mathrm{fl}} \sum_{k=0}^{N-1} H(\mu_{\pi_T, k}) + c_s \sum_{k=0}^{N-1} \Psi_{t_0}(\mu_{\pi_T, k}) + g_t\, N B.$$
  注意 $\sum_{k=0}^{N-1} H(\mu_{\pi_T, k}) = H(A_T) = N\bar h$（对每个 $\pi_T$ 均恒等）。对 $\pi_T \sim \mathrm{Unif}(S_T)$ 两边取期望，并同除以 $N > 0$：
  $$0 \;\ge\; -L_{\mathrm{fl}}\, \bar h + c_s\cdot \frac{1}{N}\sum_{k=0}^{N-1} \mathbb{E}_{\pi_T}\big[\Psi_{t_0}(\mu_{\pi_T, k})\big] + g_t\, B = -L_{\mathrm{fl}}\, \bar h + c_s\, \bar q + g_t\, B.$$
  即 **`sumA`** 证毕！

  **第 5 步（头部 $T$ 施加组合界 (B1+4)（证书 1 `Lfl` $+$ 证书 4 `chi84`）$\Longrightarrow$ 导出 `sumB`）**：  
  对每个头部步数 $k \in \{0, \dots, N-1\}$，对 $(\mu_{\pi_T, k}, J_{\theta, \sigma, k+1})$ 施加引理 L2.1 **(B1+4)**（**此处清晰地处理了中间区间 $(\delta, H_c)$**：当单步实现满足 $H(\mu_{\pi_T, k}) < H_c$ 时自动退化为证书 1 `Lfl`；当满足 $H(\mu_{\pi_T, k}) \ge H_c$ 时激活证书 4 `chi84`）：
  $$\mathcal{E}_{\lambda, \theta}\big(\mu_{\pi_T, k},\, J_{\theta, \sigma, k+1}\big) \;\ge\; -L_{\mathrm{fl}}\, H(\mu_{\pi_T, k}) + \chi_{84}\big(H(\mu_{\pi_T, k}) - H_c\big)_+.$$
  对 $k = 0, \dots, N-1$ 求和，并与 (3.2) 一同代入 (3.1)：
  $$0 \;\ge\; -L_{\mathrm{fl}}\, N\bar h + \chi_{84} \sum_{k=0}^{N-1} \big(H(\mu_{\pi_T, k}) - H_c\big)_+ + g_t\, N B.$$
  对 $\pi_T \sim \mathrm{Unif}(S_T)$ 两边取期望并同除以 $N > 0$：
  $$0 \;\ge\; -L_{\mathrm{fl}}\, \bar h + \chi_{84}\cdot \frac{1}{N}\sum_{k=0}^{N-1} \mathbb{E}_{\pi_T}\!\Big[\big(H(\mu_{\pi_T, k}) - H_c\big)_+\Big] + g_t\, B.$$
  最后，函数 $u \mapsto (u - H_c)_+$ 在 $\mathbb{R}$ 上是**凸函数**，且 $\chi_{84} > 0$。对每个 $k \in \{0, \dots, N-1\}$ 应用 Jensen 不等式：
  $$\mathbb{E}_{\pi_T}\!\Big[\big(H(\mu_{\pi_T, k}) - H_c\big)_+\Big] \;\ge\; \Big(\mathbb{E}_{\pi_T}\big[H(\mu_{\pi_T, k})\big] - H_c\Big)_+ = (h_k - H_c)_+ = r_k.$$
  代回上式即得：
  $$0 \;\ge\; -L_{\mathrm{fl}}\, \bar h + \chi_{84}\, \bar r + g_t\, B.$$
  即 **`sumB`** 证毕！$\square$

---

### 3.3 关于中间区间 $(\delta, H_c)$ 的分情形显式总结

由于 $\delta = \frac{3}{10} < \frac{21}{25} = H_c$，单步熵 $H(\mu)$ 的取值范围 $[0, 1]$ 划分为三个互斥区间，对应如下处理机制：

| $H(\mu)$ 所在区间 | 出现位置 | `sumA` 使用的证书 | `sumB` 使用的证书 | 获得的单步下界 |
| :--- | :--- | :--- | :--- | :--- |
| $[0,\, \delta]$ | 全部尾步 $\bar T$（以及可能出现的低熵头步） | 尾步用 **[3] `gt`**；头步用 **[2] `cs`** | 尾步用 **[3] `gt`**；头步用 **[1] `Lfl`** | 尾步 $+g_t H(\mu)$；头步见下方 |
| $(\delta,\, H_c)$ | 仅可能出现在头步 $T$ | **[2] `cs`**（无熵区间限制） | **[1] `Lfl`**（因 $(H(\mu)-H_c)_+ = 0$，无需激活 `chi84`） | `sumA`：$-L_{\mathrm{fl}} H + c_s \Psi_{t_0}$；`sumB`：$-L_{\mathrm{fl}} H$ |
| $[H_c,\, 1]$ | 仅可能出现在头步 $T$ | **[2] `cs`**（无熵区间限制） | **[4] `chi84`**（因 $(H(\mu)-H_c)_+ = H(\mu)-H_c$） | `sumA`：$-L_{\mathrm{fl}} H + c_s \Psi_{t_0}$；`sumB`：$-L_{\mathrm{fl}} H + \chi_{84}(H - H_c)$ |

可见：四张证书各司其职，没有任何区间遗漏。特别地，**证书 1（`Lfl`）与证书 4（`chi84`）共享同一基础负损耗系数 $-L_{\mathrm{fl}}$**，才使两段下界在 $H(\mu) = H_c$ 处连续无缝拼接为凸函数 $-L_{\mathrm{fl}} H + \chi_{84}(H - H_c)_+$，从而允许对随机排列 $\pi_T$ 应用 Jensen 不等式！

---

### 3.4 LP 全部 7 类约束的完整来源对照表

对应 `verify_cp19_part2_all_N.py` 第 34–64 行（取 $t = 0$），约束系统 $\mathcal{P}_N$ 共有 7 类不等式约束与箱式约束，全部对应如下：

| 约束标签 | 精确不等式（$N \ge 1$） | 索引范围 | 推出该约束的引理 / 定理 |
| :--- | :--- | :--- | :--- |
| **箱式界** | $0 \le h_k \le H_{\max}^{\mathbb{Q}}$，$q_k \ge 0$，$r_k \ge 0$，$B \ge 0$ | $0 \le k \le N-1$ | 引理 L3.1 (1)（假设 (H-lim) $+$ $h(p_{\lim}) < H_{\max}^{\mathbb{Q}}$） |
| **`mono`** | $h_{k+1} - h_k \le 0$ | $0 \le k \le N-2$ | 引理 L3.1 (2)（次模性 / 条件化降熵） |
| **`delta`** | $-\dfrac{1}{N}\sum_{j=0}^{N-1} h_j \le -\delta$ | $1$ 条 | 引理 L3.1 (3)（贪心算法定义） |
| **`nwf`** | $-\dfrac{1}{N}\sum_{j=0}^{N-1} h_j + \dfrac{c_N(m, k)}{N}\sum_{j=0}^{m-1} h_j \le -\left(1 - \dfrac{k}{N}\right)\delta$，其中 $c_N(m, k) := 1 - \left(1 - \dfrac{k}{N}\right)^{N/m}$ | $1 \le m, k \le N-1$（当 $N \ge 2$） | **定理 46**（`Theorems_46_47_Complete_Proofs.md` §1，随机子集 Bernoulli–NWF 贪心定理） |
| **`thm47`** | $\dfrac{c_{42} - t_0}{N - k}\sum_{j=k}^{N-1} h_j - q_k - (1 - c_{42})\dfrac{N}{N - k} B \le 0$ | $0 \le k \le N-1$ | **定理 47**（`Theorems_46_47_Complete_Proofs.md` §2，依赖 **定理 42**） |
| **`chi`** | $h_k - r_k \le H_c$ | $0 \le k \le N-1$ | 引理 L3.1 (4)（$r_k = (h_k - H_c)_+$ 的定义） |
| **`sumA`** | $-\dfrac{L_{\mathrm{fl}}}{N}\sum_{j=0}^{N-1} h_j + \dfrac{c_s}{N}\sum_{k=0}^{N-1} q_k + g_t B \le 0$ | $1$ 条 | 引理 L3.2（依赖引理 L1.2、L1.3、L2.1 (B2)+(B3)） |
| **`sumB`** | $-\dfrac{L_{\mathrm{fl}}}{N}\sum_{j=0}^{N-1} h_j + \dfrac{\chi_{84}}{N}\sum_{k=0}^{N-1} r_k + g_t B \le 0$ | $1$ 条 | 引理 L3.2（依赖引理 L1.2、L1.3、L2.1 (B1+4)+(B3) $+$ Jensen） |

---

## 4. 请求 4：从“约束组矛盾”到“定理 48”的归约与对偶

### 4.1 引理 L4.1（纯实数算术弱对偶与 Lean 证书格式 $\mathcal{D}_N$）

- **依赖**：无（纯有限和恒等式 / Abel 求和，仅涉及 $\mathbb{R}$ 上的有序域算术，与概率论和组合学完全解耦）。
- **精确陈述（引理 L4.1 — Lean 证书格式 $\mathcal{D}_N$）**：  
  固定正整数 $N \ge 1$ 及正实常数 $L_{\mathrm{fl}}, c_s, g_t, \chi_{84}, \delta, H_c, H_{\max} > 0$ 与 $0 < t_0 < c_{42} < 1$。  
  设存在**对偶见证** $\mathcal{D}_N = \big(\alpha_A,\; \alpha_B,\; \nu_0,\; \{(\nu_r, m_r, k_r, \underline{c}_r)\}_{r=1}^{R},\; u_A[0..N-1],\; u_B[0..N-1]\big)$，满足以下全部有限算术条件：
  1. **乘子非负性与上界**：
     - $\alpha_A \ge 0$，$\alpha_B \ge 0$，$\nu_0 \ge 0$；
     - 对每个 $r \in \{1, \dots, R\}$（若 $N = 1$ 则 $R = 0$）：$\nu_r \ge 0$，$m_r, k_r \in \{1, \dots, N-1\}$，且 $0 \le \underline{c}_r \le 1 - \left(1 - \dfrac{k_r}{N}\right)^{N/m_r}$；
     - 对每个 $k \in \{0, \dots, N-1\}$：$0 \le u_A[k] \le \alpha_A c_s$ 且 $0 \le u_B[k] \le \alpha_B \chi_{84}$。
  2. **定义导出量**：
     - **$B$-系数**：
       $$C_B(N) := (\alpha_A + \alpha_B) g_t - (1 - c_{42})\sum_{k=0}^{N-1} \frac{u_A[k]}{N - k};$$
     - **常数项**：
       $$\mathrm{Const}(N) := \nu_0 \delta + \sum_{r=1}^{R} \nu_r \left(1 - \frac{k_r}{N}\right)\delta - \frac{H_c}{N}\sum_{k=0}^{N-1} u_B[k];$$
     - **逐位权值与归一化前缀和**（$j, s \in \{0, \dots, N-1\}$）：
       $$W_j(N) := -(\alpha_A + \alpha_B) L_{\mathrm{fl}} - \nu_0 - \sum_{r=1}^{R} \nu_r + \sum_{r :\, j < m_r} \nu_r \underline{c}_r + (c_{42} - t_0)\sum_{k=0}^{j} \frac{u_A[k]}{N - k} + u_B[j],$$
       $$S_s(N) := \frac{1}{N}\sum_{j=0}^{s} W_j(N), \qquad M(N) := \min\!\Big(0,\; \min_{0 \le s \le N-1} S_s(N)\Big) \le 0.$$
  3. **两条核心认证不等式**：
     $$C_B(N) \ge 0 \qquad \text{且} \qquad \mathrm{Margin}(N) := \mathrm{Const}(N) + H_{\max}\cdot M(N) > 0. \tag{Cert-OK}$$

  **结论**：若存在满足 (1)–(3) 的对偶见证 $\mathcal{D}_N$，则第 3.4 节的约束系统 $\mathcal{P}_N$（含 $H_{\max}$ 上界）在 $\mathbb{R}^{3N+1}$ 中**无任何可行解**！

- **完整证明（纯实数算术 + Abel 求和）**：  
  反设存在满足 $\mathcal{P}_N$ 全部约束的实向量 $(h_0, \dots, h_{N-1}, q_0, \dots, q_{N-1}, r_0, \dots, r_{N-1}, B)$。定义加权非正组合
  $$\Sigma := \alpha_A\left(-\frac{L_{\mathrm{fl}}}{N}\sum_{j=0}^{N-1} h_j + \frac{c_s}{N}\sum_{k=0}^{N-1} q_k + g_t B\right) + \alpha_B\left(-\frac{L_{\mathrm{fl}}}{N}\sum_{j=0}^{N-1} h_j + \frac{\chi_{84}}{N}\sum_{k=0}^{N-1} r_k + g_t B\right).$$
  由 `sumA`、`sumB` 及 $\alpha_A, \alpha_B \ge 0$，必有
  $$\Sigma \le 0. \tag{4.1}$$
  下面逐项给出 $\Sigma$ 的下界：
  1. **消去 $q_k$**：因 $0 \le u_A[k] \le \alpha_A c_s$ 且 $q_k \ge 0$，有 $\alpha_A c_s q_k \ge u_A[k] q_k$。再由 `thm47`（$q_k \ge \frac{c_{42}-t_0}{N-k}\sum_{j=k}^{N-1} h_j - (1-c_{42})\frac{N}{N-k} B$）与 $u_A[k] \ge 0$，求和并交换 $(k, j)$ 顺序（$0 \le k \le j \le N-1$）：
     $$\begin{aligned}
     \frac{\alpha_A c_s}{N}\sum_{k=0}^{N-1} q_k
     &\ge \frac{1}{N}\sum_{k=0}^{N-1} u_A[k]\left(\frac{c_{42} - t_0}{N - k}\sum_{j=k}^{N-1} h_j - (1 - c_{42})\frac{N}{N - k} B\right) \\
     &= \frac{1}{N}\sum_{j=0}^{N-1} h_j \left((c_{42} - t_0)\sum_{k=0}^{j} \frac{u_A[k]}{N - k}\right) - (1 - c_{42})\left(\sum_{k=0}^{N-1} \frac{u_A[k]}{N - k}\right) B.
     \end{aligned}$$
  2. **消去 $r_k$**：因 $0 \le u_B[k] \le \alpha_B \chi_{84}$ 且 $r_k \ge 0$，有 $\alpha_B \chi_{84} r_k \ge u_B[k] r_k$。再由 `chi`（$r_k \ge h_k - H_c$）与 $u_B[k] \ge 0$：
     $$\frac{\alpha_B \chi_{84}}{N}\sum_{k=0}^{N-1} r_k \ge \frac{1}{N}\sum_{j=0}^{N-1} u_B[j]\, h_j - \frac{H_c}{N}\sum_{k=0}^{N-1} u_B[k].$$
  3. **加零项（`delta` 与 `nwf` 约束）**：
     - 由 `delta` 及 $\nu_0 \ge 0$：$0 \ge \nu_0\left(\delta - \frac{1}{N}\sum_{j=0}^{N-1} h_j\right)$；
     - 对每个 $r \in \{1, \dots, R\}$，因 $h_j \ge 0$ 且 $\underline{c}_r \le c_N(m_r, k_r)$，由 `nwf` 及 $\nu_r \ge 0$：
       $$0 \ge \nu_r\left(\left(1 - \frac{k_r}{N}\right)\delta - \frac{1}{N}\sum_{j=0}^{N-1} h_j + \frac{c_N(m_r, k_r)}{N}\sum_{j=0}^{m_r-1} h_j\right) \ge \nu_r\left(\left(1 - \frac{k_r}{N}\right)\delta - \frac{1}{N}\sum_{j=0}^{N-1} h_j + \frac{\underline{c}_r}{N}\sum_{j=0}^{m_r-1} h_j\right).$$
  4. **汇总**：将第 1、2、3 步的不等式相加代入 $\Sigma$，按 $B$、常数项与 $h_j$ 整理，即得精确代数恒等下界：
     $$\Sigma \;\ge\; C_B(N)\cdot B + \mathrm{Const}(N) + \frac{1}{N}\sum_{j=0}^{N-1} W_j(N)\, h_j.$$
     因 $C_B(N) \ge 0$ 且 $B \ge 0$，有 $C_B(N)\cdot B \ge 0$。
  5. **Abel 求和（利用 `mono` 与 $0 \le h_j \le H_{\max}$）**：  
     令 $h_N := 0$，并记差量 $\Delta_s := h_s - h_{s+1}$（$s = 0, \dots, N-1$）。由 `mono` 与 $h_{N-1} \ge 0$，对一切 $s \in \{0, \dots, N-1\}$ 均有 $\Delta_s \ge 0$，且 $\sum_{s=0}^{N-1} \Delta_s = h_0 \le H_{\max}$。利用 $h_j = \sum_{s=j}^{N-1} \Delta_s$ 交换求和次序：
     $$\frac{1}{N}\sum_{j=0}^{N-1} W_j(N)\, h_j = \frac{1}{N}\sum_{j=0}^{N-1} W_j(N) \sum_{s=j}^{N-1} \Delta_s = \sum_{s=0}^{N-1} \Delta_s \left(\frac{1}{N}\sum_{j=0}^{s} W_j(N)\right) = \sum_{s=0}^{N-1} \Delta_s\, S_s(N).$$
     因 $\Delta_s \ge 0$ 且 $S_s(N) \ge M(N)$（同时 $M(N) \le 0$ 且 $\sum_{s=0}^{N-1} \Delta_s = h_0 \le H_{\max}$）：
     $$\sum_{s=0}^{N-1} \Delta_s\, S_s(N) \ge M(N)\sum_{s=0}^{N-1} \Delta_s = M(N)\, h_0 \ge M(N)\, H_{\max}.$$
  6. 合并第 4、5 步与 (4.1) 及 (Cert-OK)：
     $$0 \ge \Sigma \ge \mathrm{Const}(N) + H_{\max}\cdot M(N) = \mathrm{Margin}(N) > 0,$$
     矛盾！故 $\mathcal{P}_N$ 不可行。$\square$

---

### 4.2 引理 L4.2（$N = 0$ 情形：直接推出矛盾）

- **依赖**：引理 L1.2、引理 L1.3、引理 L2.1 (B3)（证书 3 `gt`）、条件化降熵、假设 (H-lim) 与 $|\mathcal{F}| \ge 2$。
- **精确陈述（引理 L4.2）**：若有限并闭集族 $\mathcal{F} \subseteq \{0, 1\}^n$ 满足 $|\mathcal{F}| \ge 2$、假设 (H-lim)，且阈值贪心算法输出的活跃宇宙为空（即 $N = |T| = 0$），则推出矛盾。
- **完整证明**：
  1. 因为 $N = 0$，贪心算法在第 $0$ 步即停止，故对一切坐标 $s \in [n]$ 有 $H(A_s) = H(A_s \mid \emptyset) \le \delta$。
  2. 取自然坐标序 $\sigma = (1, 2, \dots, n)$。对每个 $s \in [n]$，由条件化降熵：
     $$H(\mu_{\sigma, s}) = H(A_s \mid A_{<s}) \le H(A_s) \le \delta.$$
  3. 同时由假设 (H-lim) 有 $\int_0^1 x\, d\mu_{\sigma, s}(x) = p_s \le p_{\lim}$，由引理 L1.2 有 $J_{\theta, \sigma, s} \succeq \mu_{\sigma, s} \otimes \mu_{\sigma, s}$。故对所有 $s \in [n]$ 均可施加引理 L2.1 **(B3)**（证书 3 `gt`）：
     $$\mathcal{E}_{\lambda, \theta}\big(\mu_{\sigma, s},\, J_{\theta, \sigma, s}\big) \ge g_t\, H(\mu_{\sigma, s}).$$
  4. 按第 3.2 节 (3.1) 式对 $s = 1, \dots, n$ 求和（由引理 L1.3 在 $\theta = 0$ 与 $\theta = \frac{4}{25}$ 做 $\lambda$ 凸组合）：
     $$0 \ge \sum_{s=1}^{n} \mathcal{E}_{\lambda, \theta}\big(\mu_{\sigma, s},\, J_{\theta, \sigma, s}\big) \ge g_t \sum_{s=1}^{n} H(A_s \mid A_{<s}) = g_t\, H(A).$$
  5. 但因 $|\mathcal{F}| \ge 2$ 且 $A \sim \mathrm{Unif}(\mathcal{F})$，有 $H(A) = \log_2 |\mathcal{F}| \ge \log_2 2 = 1 > 0$；又 $g_t = \frac{152303}{10000000} > 0$，故
     $$0 \ge g_t\, H(A) \ge g_t = \frac{152303}{10000000} > 0,$$
     矛盾！$\square$

---

### 4.3 引理 L4.3（$N \ge 1300$ 的精确有理解析连续对偶与统一严格证明）

- **依赖**：引理 L4.1（弱对偶证书格式 $\mathcal{D}_N$）$+$ 一元微积分（Riemann 和单调界、Fubini 交换积分次序、中值定理）$+$ 10 个有限区间端点/驻点数值不等式的 Arb/Lean 验证。

#### 精确有理连续对偶见证 $\mathcal{D}_{\mathrm{cont}}$

给定以下全部精确有理参数（已在 Python 中用精确有理数 + 高精度核算验证全部不等式）：
- $\alpha_A := \dfrac{964636}{10^6}$，$\alpha_B := \dfrac{35364}{10^6}$（注意 $\alpha_A + \alpha_B = 1$），$\nu_0 := 0$；
- 截断点：$t_A := \dfrac{4174739}{10^7}$，$t_{B1} := \dfrac{666112}{10^7}$，$t_{B2} := \dfrac{2905759}{10^7}$；
- 常数：$C_{\mathrm{base}} := -\dfrac{797830}{10^9}$，以及精确有理数
  $$\kappa_A := (c_{42} - t_0)\, \alpha_A\, c_s = \frac{1161994752246064071}{500000000000000000000} \approx 0.002323989504492128;$$
- $R = 6$ 组 NWF 连续三元组 $(\nu_r, x_r, y_r)$：

| $r$ | $\nu_r$ | $x_r$ | $y_r$ |
| :-: | :--- | :--- | :--- |
| $1$ | $\dfrac{138322}{10^9}$ | $\dfrac{221}{600}$ | $\dfrac{184}{600}$ |
| $2$ | $\dfrac{53195}{10^9}$ | $\dfrac{233}{600}$ | $\dfrac{196}{600}$ |
| $3$ | $\dfrac{114711}{10^9}$ | $\dfrac{245}{600}$ | $\dfrac{208}{600}$ |
| $4$ | $\dfrac{87027}{10^9}$ | $\dfrac{245}{600}$ | $\dfrac{221}{600}$ |
| $5$ | $\dfrac{111819}{10^9}$ | $\dfrac{257}{600}$ | $\dfrac{233}{600}$ |
| $6$ | $\dfrac{89106}{10^9}$ | $\dfrac{269}{600}$ | $\dfrac{245}{600}$ |

定义连续函数 $u_B : [0, 1] \to [0, \alpha_B \chi_{84}]$：
$$u_B(t) := \begin{cases}
\alpha_B \chi_{84}, & 0 \le t \le t_{B1}, \\
-C_{\mathrm{base}} - \kappa_A (-\ln(1 - t)), & t_{B1} < t < t_{B2}, \\
0, & t_{B2} \le t \le 1.
\end{cases}$$
（直接验证两个端点数值：
$-C_{\mathrm{base}} - \kappa_A(-\ln(1 - t_{B1})) \approx 0.000637629398 < 0.000637630602 = \alpha_B \chi_{84}$；
$-C_{\mathrm{base}} - \kappa_A(-\ln(1 - t_{B2})) \approx +3.016 \times 10^{-10} > 0$。
因 $\kappa_A > 0$ 且 $t \mapsto -\ln(1-t)$ 在 $[0, 1)$ 上严格递增，故 $u_B(t)$ 在 $[0, 1]$ 上**非增**且恒满足 $0 \le u_B(t) \le \alpha_B \chi_{84}$！）

#### 对任意整数 $N \ge N_0 := 1300$ 的显式离散实例化 $\mathcal{D}_N$

对任意 $N \ge 1300$，令 $K_A := \lfloor t_A N \rfloor$，$\theta_N := t_A N - K_A \in [0, 1)$，定义 $\mathcal{D}_N$：
- $\alpha_A, \alpha_B, \nu_0 = 0$ 取上述有理值；
- 对每个 $r \in \{1, \dots, 6\}$，令 $m_r := \lfloor y_r N \rfloor$，$k_r := \lfloor x_r N \rfloor$，$\underline{c}_r := c_N(m_r, k_r) = 1 - \left(1 - \dfrac{k_r}{N}\right)^{N/m_r}$；
  （检验指标范围：因 $N \ge 1300$ 且 $\frac{184}{600} \le y_r, x_r \le \frac{269}{600}$，有 $398 \le m_r, k_r \le 582 < N$，故 $1 \le m_r, k_r \le N - 1$ 恒成立。）
- 对 $k \in \{0, \dots, N-1\}$：
  $$u_A[k] := \begin{cases} \alpha_A c_s, & 0 \le k \le K_A - 1, \\ \theta_N \alpha_A c_s, & k = K_A, \\ 0, & k > K_A, \end{cases} \qquad u_B[k] := u_B\!\left(\frac{k+1}{N}\right).$$
  显然对一切 $k$ 有 $0 \le u_A[k] \le \alpha_A c_s$ 且 $0 \le u_B[k] \le \alpha_B \chi_{84}$。

#### 精确陈述（引理 L4.3）

对一切整数 $N \ge N_0 = 1300$，上述显式对偶见证 $\mathcal{D}_N$ 满足引理 L4.1 的全部条件 (1)–(3)（以 $H_{\max} := H_{\max}^{\mathbb{Q}} = \frac{480129}{500000}$），从而对一切 $N \ge 1300$，约束系统 $\mathcal{P}_N$ 不可行。

#### 完整证明（含无损界、精确 $E_A^{\mathrm{exact}} = 0$ 简化与 $E_B, E_{\mathrm{nwf}}$ 推导）

先定义连续极限量（令 $c(x, y) := 1 - (1 - x)^{1/y}$）：
$$C_{B, \mathrm{cont}} := (\alpha_A + \alpha_B) g_t - (1 - c_{42})\, \alpha_A c_s\big(-\ln(1 - t_A)\big),$$
$$\mathrm{Const}_{\mathrm{cont}} := \sum_{r=1}^{6} \nu_r (1 - x_r)\delta - H_c \int_0^1 u_B(t)\, dt,$$
$$P_{\mathrm{cont}}(t) := -\left((\alpha_A + \alpha_B)L_{\mathrm{fl}} + \sum_{r=1}^{6} \nu_r\right) t + \sum_{r=1}^{6} \nu_r c(x_r, y_r) \min(t, y_r) + A_{\mathrm{cont}}(t) + B_{\mathrm{cont}}(t),$$
其中：
$$A_{\mathrm{cont}}(t) := \kappa_A \int_0^t \big(-\ln(1 - \min(u, t_A))\big)\, du, \qquad B_{\mathrm{cont}}(t) := \int_0^t u_B(u)\, du.$$

---

**第 1 步（$C_B(N) \ge C_{B, \mathrm{cont}} > 0$ 对一切 $N \ge 1$ 无任何 $O(1/N)$ 误差）**：  
考察函数 $v \mapsto \frac{1}{1-v}$ 在 $[0, t_A]$ 上**严格递增**。因此对每个整格子区间 $[\frac{k}{N}, \frac{k+1}{N}]$（$0 \le k \le K_A - 1$）与最后半格子区间 $[\frac{K_A}{N}, \frac{K_A + \theta_N}{N}] = [\frac{K_A}{N}, t_A]$，左端点 Riemann 和严格小于等于定积分：
$$\frac{1}{N - k} = \frac{1}{N}\cdot \frac{1}{1 - k/N} \le \int_{k/N}^{(k+1)/N} \frac{dv}{1-v}, \qquad \frac{\theta_N}{N - K_A} = \frac{\theta_N}{N}\cdot \frac{1}{1 - K_A/N} \le \int_{K_A/N}^{t_A} \frac{dv}{1-v}.$$
求和即得
$$\sum_{k=0}^{N-1} \frac{u_A[k]}{N - k} = \alpha_A c_s\left(\sum_{k=0}^{K_A-1} \frac{1}{N-k} + \frac{\theta_N}{N-K_A}\right) \le \alpha_A c_s \int_0^{t_A} \frac{dv}{1-v} = \alpha_A c_s\big(-\ln(1 - t_A)\big).$$
故对一切 $N \ge 1$，
$$C_B(N) \ge C_{B, \mathrm{cont}} \approx +2.1945 \times 10^{-9} > 0.$$

---

**第 2 步（$\mathrm{Const}(N) \ge \mathrm{Const}_{\mathrm{cont}}$ 对一切 $N \ge 1$ 无任何 $O(1/N)$ 误差）**：  
1. 对每个 $r$，因 $k_r = \lfloor x_r N \rfloor \le x_r N$，有 $1 - \frac{k_r}{N} \ge 1 - x_r$，故 $\sum_r \nu_r(1 - \frac{k_r}{N})\delta \ge \sum_r \nu_r(1 - x_r)\delta$。
2. 因 $u_B(t)$ 在 $[0, 1]$ 上**非增**，右端点 Riemann 和不超过定积分：
   $$\frac{1}{N}\sum_{k=0}^{N-1} u_B\!\left(\frac{k+1}{N}\right) = \sum_{k=0}^{N-1} \frac{1}{N} u_B\!\left(\frac{k+1}{N}\right) \le \sum_{k=0}^{N-1} \int_{k/N}^{(k+1)/N} u_B(t)\, dt = \int_0^1 u_B(t)\, dt.$$
   乘以 $-H_c < 0$ 反向，故 $\mathrm{Const}(N) \ge \mathrm{Const}_{\mathrm{cont}}$（解析闭式：$\int_0^1 u_B(t)\, dt = \alpha_B \chi_{84} t_{B1} - C_{\mathrm{base}}(t_{B2} - t_{B1}) - \kappa_A\big[F(t_{B2}) - F(t_{B1})\big]$，其中 $F(t) := (1-t)(\ln(1-t) - 1)$ 满足 $F'(t) = -\ln(1-t)$；数值 $\mathrm{Const}_{\mathrm{cont}} \approx +7.310170 \times 10^{-6}$）。

---

**第 3 步（前缀和 $S_s(N)$ 与 $P_{\mathrm{cont}}(\frac{s+1}{N})$ 的逐项精确误差分析）**：  
固定 $s \in \{0, \dots, N-1\}$，记 $t := \frac{s+1}{N} \in (0, 1]$。将 $S_s(N) = \frac{1}{N}\sum_{j=0}^{s} W_j(N)$ 拆分为四部分：
$$S_s(N) = -\left((\alpha_A + \alpha_B)L_{\mathrm{fl}} + \sum_{r=1}^{6} \nu_r\right) t + \mathrm{NWF}_s(N) + A_s(N) + B_s(N).$$
线性首项与 $P_{\mathrm{cont}}(t)$ 的首项**精确相等**。对其余三项逐一给出严格下界：

1. **项 $A_s(N)$（★ 面向 Lean 的零误差 Fubini 精确简化：$E_A^{\mathrm{exact}} = 0$ ★）**：  
   将 $A_s(N) := \frac{c_{42} - t_0}{N}\sum_{j=0}^{s} \sum_{k=0}^{j} \frac{u_A[k]}{N - k}$ 交换 $(j, k)$ 求和次序（$0 \le k \le j \le s$）：
   $$A_s(N) = \frac{c_{42} - t_0}{N}\sum_{k=0}^{s} \frac{(s + 1 - k)\, u_A[k]}{N - k} = \kappa_A\left[\frac{1}{N}\sum_{k=0}^{\min(s,\, K_A - 1)} \frac{t - k/N}{1 - k/N} + \mathbf{1}_{\{s \ge K_A\}} \frac{\theta_N}{N}\cdot \frac{t - K_A/N}{1 - K_A/N}\right].$$
   另一方面，对 $A_{\mathrm{cont}}(t)$ 应用 Fubini 定理（代入 $-\ln(1 - \min(u, t_A)) = \int_0^{\min(u, t_A)} \frac{dv}{1-v}$）：
   $$A_{\mathrm{cont}}(t) = \kappa_A \int_0^t \int_0^{\min(u, t_A)} \frac{dv}{1-v}\, du = \kappa_A \int_0^{\min(t, t_A)} \frac{t - v}{1 - v}\, dv.$$
   固定 $t \in (0, 1]$，考察被积函数 $g_t(v) := \frac{t - v}{1 - v} = 1 - \frac{1 - t}{1 - v}$。其在 $[0, \min(t, t_A)]$ 上的导数为
   $$g_t'(v) = -\frac{1 - t}{(1 - v)^2} \le 0,$$
   故 $g_t(v)$ **非增**！因而左端点 Riemann 和**大于等于**定积分：
   - 若 $s \le K_A - 1$，则 $t = \frac{s+1}{N} \le \frac{K_A}{N} \le t_A$，故 $\min(t, t_A) = \frac{s+1}{N}$，且
     $$\int_0^{(s+1)/N} g_t(v)\, dv = \sum_{k=0}^{s} \int_{k/N}^{(k+1)/N} g_t(v)\, dv \le \sum_{k=0}^{s} \frac{1}{N}\, g_t\!\left(\frac{k}{N}\right) = \frac{A_s(N)}{\kappa_A};$$
   - 若 $s \ge K_A$，则 $t = \frac{s+1}{N} \ge \frac{K_A + 1}{N} > t_A$，故 $\min(t, t_A) = t_A = \frac{K_A + \theta_N}{N}$，且
     $$\int_0^{t_A} g_t(v)\, dv = \sum_{k=0}^{K_A - 1} \int_{k/N}^{(k+1)/N} g_t(v)\, dv + \int_{K_A/N}^{t_A} g_t(v)\, dv \le \sum_{k=0}^{K_A - 1} \frac{1}{N}\, g_t\!\left(\frac{k}{N}\right) + \frac{\theta_N}{N}\, g_t\!\left(\frac{K_A}{N}\right) = \frac{A_s(N)}{\kappa_A}.$$
   综合两种情形，对一切 $N \ge 1$ 和一切 $0 \le s \le N-1$，均有**零负误差**：
   $$A_s(N) \;\ge\; A_{\mathrm{cont}}(t) \qquad \big(\text{即 } E_A^{\mathrm{exact}} = 0\big)!$$
   > **与代码 `verify_cp19_part2_all_N.py` 第 386 行的兼容说明**：代码采用了一个更保守但无需 Fubini 的直接离散步进界 $E_A^{\mathrm{code}} := \kappa_A t_A\left(1 + \frac{1}{(1 - t_A) N_0}\right) \approx 9.715 \times 10^{-4}$（源自对内层和与外层和分别做右/左端偏移比较）。因为 $E_A^{\mathrm{exact}} = 0 < E_A^{\mathrm{code}}$，两种误差界均可使 $N \ge 1300$ 严格通过；强烈推荐在 Lean 4 中直接采用上述 6 行 Fubini 证明（不仅省去整个 $E_A$ 项，还将 $N_0 = 1300$ 处的总余量从 $+1.944 \times 10^{-7}$ 扩大 $4.7$ 倍至 $+9.120 \times 10^{-7}$）。

2. **项 $B_s(N)$（误差常数 $E_B := \alpha_B \chi_{84}$）**：  
   $B_s(N) = \frac{1}{N}\sum_{j=0}^{s} u_B\!\left(\frac{j+1}{N}\right)$。因 $u_B$ 非增且 $0 \le u_B \le \alpha_B \chi_{84}$，逐段积分比较并裂项相消：
   $$\begin{aligned}
   B_{\mathrm{cont}}(t) - B_s(N)
   &= \sum_{j=0}^{s} \int_{j/N}^{(j+1)/N} \left(u_B(u) - u_B\!\left(\frac{j+1}{N}\right)\right) du \\
   &\le \frac{1}{N}\sum_{j=0}^{s} \left(u_B\!\left(\frac{j}{N}\right) - u_B\!\left(\frac{j+1}{N}\right)\right) = \frac{u_B(0) - u_B(t)}{N} \le \frac{\alpha_B \chi_{84}}{N} =: \frac{E_B}{N}.
   \end{aligned}$$
   故 $B_s(N) \ge B_{\mathrm{cont}}(t) - \dfrac{E_B}{N}$。

3. **项 $\mathrm{NWF}_s(N)$（误差常数 $E_{\mathrm{nwf}}$）**：  
   记 $x_{r, N} := \frac{k_r}{N} \in (x_r - \frac{1}{N}, x_r]$，$y_{r, N} := \frac{m_r}{N} \in (y_r - \frac{1}{N}, y_r]$。则
   $$\mathrm{NWF}_s(N) = \sum_{r=1}^{6} \nu_r\, c_N(m_r, k_r)\, \min(t, y_{r, N}).$$
   固定一个 $r \in \{1, \dots, 6\}$，比较 $c(x_r, y_r)\min(t, y_r)$ 与 $c_N(m_r, k_r)\min(t, y_{r, N})$：
   - **子步 3a**：因 $0 < y_{r, N} \le y_r$，有 $N / m_r = 1 / y_{r, N} \ge 1 / y_r$；又 $1 - x_{r, N} \in (0, 1)$，底数小于 $1$ 时指数越大幂越小，故
     $$(1 - x_{r, N})^{N/m_r} \le (1 - x_{r, N})^{1/y_r} \implies c_N(m_r, k_r) \ge 1 - (1 - x_{r, N})^{1/y_r}.$$
   - **子步 3b**：令 $\varphi_r(u) := u^{1/y_r}$。由表知 $y_r \le \frac{245}{600} < \frac{1}{2}$，故指数 $\frac{1}{y_r} > 2$，导数 $\varphi_r'(u) = \frac{1}{y_r} u^{1/y_r - 1}$ 在 $[0, 1]$ 上递增。对区间 $[1 - x_r,\, 1 - x_{r, N}] \subseteq \big[1 - x_r,\, \min(1,\, 1 - x_r + 1/N_0)\big]$ 用中值定理，结合 $0 \le (1 - x_{r, N}) - (1 - x_r) = x_r - x_{r, N} < \frac{1}{N}$：
     $$c(x_r, y_r) - c_N(m_r, k_r) \le (1 - x_{r, N})^{1/y_r} - (1 - x_r)^{1/y_r} \le \frac{1}{N y_r}\left(\min\!\left(1,\, 1 - x_r + \frac{1}{N_0}\right)\right)^{1/y_r - 1}.$$
   - **子步 3c**：拆写差值
     $$\begin{aligned}
     &c(x_r, y_r)\min(t, y_r) - c_N(m_r, k_r)\min(t, y_{r, N}) \\
     &\quad = c(x_r, y_r)\big(\min(t, y_r) - \min(t, y_{r, N})\big) + \big(c(x_r, y_r) - c_N(m_r, k_r)\big)\min(t, y_{r, N}).
     \end{aligned}$$
     对第一项：由 $0 \le y_r - y_{r, N} < \frac{1}{N}$ 与 $\min(t, \cdot)$ 的 1-Lipschitz 性，有 $0 \le \min(t, y_r) - \min(t, y_{r, N}) \le \frac{1}{N}$；  
     对第二项：注意到 $0 \le \min(t, y_{r, N}) \le y_{r, N} \le y_r$，无论 $c(x_r, y_r) - c_N(m_r, k_r)$ 正负如何，乘以 $\min(t, y_{r, N}) \in [0, y_r]$ 后均有因子 $y_r$ 与 $\frac{1}{y_r}$ 精确相消！因此
     $$c(x_r, y_r)\min(t, y_r) - c_N(m_r, k_r)\min(t, y_{r, N}) \le \frac{1}{N}\left[c(x_r, y_r) + \left(\min\!\left(1,\, 1 - x_r + \frac{1}{N_0}\right)\right)^{1/y_r - 1}\right].$$
   按 $\nu_r > 0$ 加权求和，记
   $$E_{\mathrm{nwf}} := \sum_{r=1}^{6} \nu_r\left[c(x_r, y_r) + \left(\min\!\left(1,\, 1 - x_r + \frac{1}{N_0}\right)\right)^{1/y_r - 1}\right] \approx 6.888476 \times 10^{-4},$$
   即得 $\mathrm{NWF}_s(N) \ge \sum_{r=1}^{6} \nu_r c(x_r, y_r)\min(t, y_r) - \dfrac{E_{\mathrm{nwf}}}{N}$。

**汇总第 3 步**：对一切 $N \ge N_0 = 1300$ 与一切 $s \in \{0, \dots, N-1\}$，
$$S_s(N) \;\ge\; P_{\mathrm{cont}}\!\left(\frac{s+1}{N}\right) - \frac{E_B + E_{\mathrm{nwf}}}{N} \;\ge\; \min_{t \in [0, 1]} P_{\mathrm{cont}}(t) - \frac{E_B + E_{\mathrm{nwf}}}{N_0},$$
从而（注意到 $P_{\mathrm{cont}}(0) = 0$，故 $\min_{t \in [0,1]} P_{\mathrm{cont}}(t) \le 0$）：
$$M(N) = \min\!\Big(0,\, \min_{0 \le s \le N-1} S_s(N)\Big) \;\ge\; \min_{t \in [0, 1]} P_{\mathrm{cont}}(t) - \frac{E_B + E_{\mathrm{nwf}}}{N_0}.$$

---

**第 4 步（$P_{\mathrm{cont}}(t)$ 在 $[0, 1]$ 上全局最小值的有限点精确解析归约）**：  
$P_{\mathrm{cont}}(t)$ 是 $[0, 1]$ 上的连续分段光滑函数，其全部不可微折点集合由 $11$ 个精确有理断点组成：
$$\{0,\; t_{B1},\; t_{B2},\; y_1,\; y_2,\; y_3,\; y_4,\; y_5,\; y_6,\; t_A,\; 1\}$$
（满足严格递增序 $0 < t_{B1} < t_{B2} < y_1 < y_2 < y_3 < y_4 < y_5 < y_6 < t_A < 1$），将 $[0, 1]$ 划分为 $10$ 个开子区间 $(a_i, b_i)$。在每个子区间 $(a_i, b_i)$ 上，$P_{\mathrm{cont}}'(t)$ 的一阶与二阶导数结构完全显式：
1. **在 $[0, t_{B1}]$ 上**：$u_B \equiv \alpha_B \chi_{84}$ 为常数，$t < t_A$，故 $P_{\mathrm{cont}}''(t) = \frac{\kappa_A}{1 - t} > 0$，$P_{\mathrm{cont}}$ **严格凸**，最小值只可能在端点 $0, t_{B1}$ 或唯一驻点 $t^*$（满足 $P_{\mathrm{cont}}'(t^*) = 0$，有显式解 $t^* = 1 - \exp(W_{\mathrm{const}} / \kappa_A)$）处取得。
2. **在 $[t_{B1}, t_{B2}]$ 上**：$u_B(t) = -C_{\mathrm{base}} - \kappa_A(-\ln(1-t))$ 与 $A_{\mathrm{cont}}'(t) = \kappa_A(-\ln(1-t))$ **精确抵消**！因此 $P_{\mathrm{cont}}''(t) \equiv 0$，$P_{\mathrm{cont}}$ 在 $[t_{B1}, t_{B2}]$ 上**精确为线性函数**，最小值必在端点 $t_{B1}, t_{B2}$ 处取得！
3. **在 $[t_{B2}, t_A]$ 内的 7 个子区间 $[t_{B2}, y_1], [y_1, y_2], \dots, [y_6, t_A]$ 上**：$u_B \equiv 0$，$t < t_A$，故 $P_{\mathrm{cont}}''(t) = \frac{\kappa_A}{1-t} > 0$，$P_{\mathrm{cont}}$ 在每个子区间上**严格凸**，最小值只可能在子区间端点或唯一显式驻点处取得。
4. **在 $[t_A, 1]$ 上**：$u_B \equiv 0$ 且 $A_{\mathrm{cont}}'(t) \equiv \kappa_A(-\ln(1-t_A))$ 为常数，故 $P_{\mathrm{cont}}$ **精确为线性函数**，最小值必在端点 $t_A, 1$ 处取得。

因此，确定 $\min_{t \in [0, 1]} P_{\mathrm{cont}}(t)$ 严格归约为对至多 $11$ 个有理断点与至多 $8$ 个显式对数/指数驻点求值！

---

**第 5 步（最终数值不等式与余量核验）**：  
在 Arb / Lean 中仅需验证以下一组有限点实数不等式（全部量均为给定精确有理数的初等函数）：
1. $C_{B, \mathrm{cont}} > 0$（实际值 $+2.1945 \times 10^{-9}$）；
2. $0 \le -C_{\mathrm{base}} - \kappa_A(-\ln(1-t_{B2}))$ 且 $-C_{\mathrm{base}} - \kappa_A(-\ln(1-t_{B1})) \le \alpha_B \chi_{84}$；
3. 定义 $M_{\mathrm{cont}} := \min_{t \in [0, 1]} P_{\mathrm{cont}}(t)$（实际值 $-5.642602 \times 10^{-6}$），验证
   $$\mathrm{Const}_{\mathrm{cont}} + H_{\max}^{\mathbb{Q}} \cdot M_{\mathrm{cont}} - H_{\max}^{\mathbb{Q}} \cdot \frac{E_B + E_{\mathrm{nwf}}}{1300} > 0.$$
   （实测精确数值：
   - 连续极限余量：$\mathrm{Const}_{\mathrm{cont}} + H_{\max}^{\mathbb{Q}} M_{\mathrm{cont}} \approx +1.891817 \times 10^{-6}$；
   - 采用精确 $E_A^{\mathrm{exact}} = 0$ 时，$O(1/1300)$ 误差为 $-9.79816 \times 10^{-7}$，净余量 **$+9.1200 \times 10^{-7} > 0$**；
   - 即使采用代码保守界 $E_A^{\mathrm{code}}$，$O(1/1300)$ 误差为 $-1.69741 \times 10^{-6}$，净余量仍为 **$+1.9440 \times 10^{-7} > 0$**。）

综合第 1–5 步，对一切 $N \ge 1300$，均有 $C_B(N) > 0$ 且 $\mathrm{Margin}(N) > 0$，由引理 L4.1 得 $\mathcal{P}_N$ 不可行。$\square$

---

### 4.4 有限情形 $1 \le N \le 1299$ 的证书格式一致性确认

核查 `verify_cp19_part2_all_N.py` 第 83–164 行（函数 `verify_finite_N_dual_ieee`）与第 456–480 行可知，对每一个有限整数 $N \in \{1, 2, \dots, 1299\}$，验证器所检验的对偶见证与**引理 L4.1 定义的证书格式 $\mathcal{D}_N$ 完全一致**：
- 导出形式：对每个 $N \in \{1, \dots, 1299\}$，可导出精确有理元组
  $$\mathcal{D}_N = \big(\alpha_A,\; \alpha_B,\; \nu_0,\; \{(\nu_r, m_r, k_r, \underline{c}_r)\}_{r=1}^{R},\; u_A[0..N-1],\; u_B[0..N-1]\big) \in \mathbb{Q}_{\ge 0}^{\cdots},$$
  其中将每个 $\underline{c}_r \in \mathbb{Q}_{\ge 0}$ 取为 $1 - (1 - k_r/N)^{N/m_r}$ 的精确有理下界（仅对 $N \ge 2$ 存在 NWF 项，且 $N = 1$ 时 $R = 0$）。
- **面向 Lean 的极大便利**：一旦 $\underline{c}_r \in \mathbb{Q}$ 经 Arb（或直接用整数次幂有理不等式 $(1 - \underline{c}_r)^{m_r} \ge (1 - k_r/N)^N$！——注意**无需任何实数幂或对数**，因为 $m_r, N \in \mathbb{Z}_{\ge 1}$，只需验证有理数整数幂不等式 $(1 - \underline{c}_r)^{m_r} \ge (1 - k_r/N)^N$ 即可推出 $\underline{c}_r \le 1 - (1 - k_r/N)^{N/m_r}$！）验证通过，则引理 L4.1 中的 (1)–(3)（含 $C_B(N) \ge 0$ 与 $\mathrm{Const}(N) + H_{\max}^{\mathbb{Q}} M(N) > 0$）**完全化为纯有理数算术 `norm_num` / `decide` 验证**，零浮点、零超越函数！
- 实测结果（`verify_cp19_part2_all_N.py`）：全部 $1299$ 个整数 $N = 1, \dots, 1299$ 全部严格通过，其中 $N = 120, \dots, 1299$（$1180$ 个）直接复用单一解析对偶实例，$N = 1, \dots, 119$（$119$ 个）由精确 LP 对偶见证通过，全区间最小认证余量为 $+1.16 \times 10^{-7} > 0$。

---

## 5. 请求 5：定理 48 的完整证明骨架与边界情形审计

### 5.1 定理 48 的精确陈述（严格不等式 $>$）

- **定理 48（Checkpoint 19 无条件全维度新世界纪录）**：  
  设 $n \in \mathbb{Z}_{\ge 1}$，$\mathcal{F} \subseteq \{0, 1\}^n$ 为任意有限并闭集族且满足 $|\mathcal{F}| \ge 2$。记 $p_i := |\{a \in \mathcal{F} : a_i = 1\}| / |\mathcal{F}|$（$i = 1, \dots, n$）。则必有**严格不等式**：
  $$\max_{1 \le i \le n} p_i \;>\; p_{\lim} = \frac{19159}{50000} = 0.383180000.$$

> **为什么可以证到严格不等式 $>$ 而不仅仅是 $\ge$？**  
> 因为在全篇反证假设 (H-lim) 中，我们假设的是**非严格不等式** $\max_{1 \le i \le n} p_i \le p_{\lim}$（即对一切 $i \in [n]$ 有 $p_i \le p_{\lim}$），并在这一假设下导出严格矛盾（$0 \ge g_t > 0$ 或 $0 \ge \mathrm{Margin}(N) > 0$）。因此反证假设为假，其逻辑否定即为严格不等式 $\max_{1 \le i \le n} p_i > p_{\lim}$！（从而自然蕴含 $\max_i p_i \ge \frac{19159}{50000}$。）

---

### 5.2 完整证明骨架（逐步串联请求 1–4）

**证明**：  
反设定理 48 不成立，即假设对一切坐标 $i \in [n]$ 均有
$$p_i \le p_{\lim} = \frac{19159}{50000}. \tag{H-lim}$$
令 $A = (A_1, \dots, A_n) \sim \mathrm{Unif}(\mathcal{F})$。以阈值 $\delta = \frac{3}{10}$ 执行阈值贪心算法（`Theorems_46_47_Complete_Proofs.md` §0），得到活跃宇宙 $T \subseteq [n]$ 及基数 $N := |T| \in \{0, 1, \dots, n\}$。按 $N$ 的取值穷尽分为三种情形：

1. **情形 1：$N = 0$**。  
   直接引用 **引理 L4.2**（依赖引理 L1.2、L1.3、L2.1 (B3) 与 $|\mathcal{F}| \ge 2$），得到 $0 \ge g_t H(A) \ge g_t > 0$，矛盾。

2. **情形 2：$1 \le N \le 1299$**。  
   按第 3.1 节由 $A$ 与 $T$ 定义真实熵向量 $x = (h_0, \dots, h_{N-1}, q_0, \dots, q_{N-1}, r_0, \dots, r_{N-1}, B) \in \mathbb{R}^{3N+1}$。依次验证 $x$ 满足约束系统 $\mathcal{P}_N$ 的全部约束：
   - 箱式界（含 $h_k \le H_{\max}^{\mathbb{Q}}$）、`mono`、`delta`、`chi`：由 **引理 L3.1**（依赖假设 (H-lim) 与单点界 $h(p_{\lim}) < H_{\max}^{\mathbb{Q}}$）；
   - `nwf`（当 $N \ge 2$）：由 **定理 46**（`Theorems_46_47_Complete_Proofs.md` §1）；
   - `thm47`：由 **定理 47**（`Theorems_46_47_Complete_Proofs.md` §2），其所依赖的加权熵下界由 **定理 42**（第 1.5 节，依赖引理 L1.1–L1.4）保证；
   - `sumA` 与 `sumB`：由 **引理 L3.2**（第 3.2 节，依赖引理 L1.2、L1.3 与第 2 节四张连续证书的提升 **引理 L2.1**）。

   因此 $\mathcal{P}_N$ 存在可行解 $x$。另一方面，对该固定整数 $N \in \{1, \dots, 1299\}$，由第 4.4 节的有理对偶见证 $\mathcal{D}_N$ 与 **引理 L4.1**，约束系统 $\mathcal{P}_N$ 无任何可行解，矛盾！

3. **情形 3：$N \ge 1300$**。  
   同情形 2，真实熵向量 $x$ 是约束系统 $\mathcal{P}_N$ 的可行解。另一方面，由 **引理 L4.3**（利用第 4.3 节精确有理连续对偶的离散实例化与 **引理 L4.1**），对一切 $N \ge 1300$，约束系统 $\mathcal{P}_N$ 均无任何可行解，矛盾！

三种情形穷尽了 $N \in \mathbb{Z}_{\ge 0}$ 的全部可能，均导出矛盾。故反证假设 (H-lim) 不成立，必有 $\max_{1 \le i \le n} p_i > \frac{19159}{50000}$。$\square$

---

### 5.3 全部边界与退化情形逐项核查表

| 边界情形 | 是否可能发生？ | 在证明中如何被无漏洞处理？ |
| :--- | :--- | :--- |
| **$n = 1$** | 可能（此时 $\mathcal{F} = \{0, 1\}$，$|\mathcal{F}| = 2$，$p_1 = 1/2$） | 若反设 $p_1 \le p_{\lim}$，实际上 $p_1 = 1/2 > p_{\lim}$ 已矛盾；即便不特判，按通用流程 $H(A_1) = 1 > \delta$ 故 $N = 1$，$\bar T = \emptyset$，归入情形 2（$N = 1$）仍导出矛盾。 |
| **$|\mathcal{F}| = 2$** | 可能（例如 $\mathcal{F} = \{0^n, v\}$，$v \ne 0^n$） | $H(A) = \log_2 2 = 1 > 0$，引理 L4.2（$N = 0$）严格有效；此时所有非零坐标 $p_i = 1/2 > p_{\lim}$。 |
| **$|\mathcal{F}| = 1$** | 被定理前提 $|\mathcal{F}| \ge 2$ 排除 | 当 $\mathcal{F} = \{\emptyset\}$ 时所有 $p_i = 0$，猜想本身即要求 $|\mathcal{F}| \ge 2$（等价于存在非空集合或至少两元素）。 |
| **$\bar T = \emptyset$（$N = n, M = 0$）** | 可能 | 此时 $A_{\bar T}$ 为空向量，$B = \frac{1}{N} H(\emptyset \mid A_T) = 0$。第 3.2 节 (3.2) 式尾部求和为空和 $0 = g_t N B$，引理 L3.2 与定理 47 均无条件成立。 |
| **$p_i = 0$（某坐标恒为 $0$）** | 可能 | $H(A_i) = 0 \le \delta$，故 $i \notin T$（必落入 $\bar T$）；且 $p_i = 0 \le p_{\lim}$ 满足 (H-lim)，$x_k(a) = 0$ 时 $h(0) = 0$、$f_m(0) = 0$，全部公式处处良定义。 |
| **$p_i = 1$（某坐标恒为 $1$）** | 在假设 (H-lim) 下不可能 | 因为 $p_i \le p_{\lim} < 1$ 已直接排除 $p_i = 1$；即便在定理 42（不假设 (H-lim)）中，$x_k(a) = 1$ 时 $h(1) = 0$、$f_m(1) = 0$，公式仍处处良定义。 |
| **条件纤维 $|\mathcal{F}_a| = 1$** | 在定理 47 内部可能出现 | 定理 42 已明确证明覆盖 $|\mathcal{G}| = 1$（此时 $H(Y) = 0$，不等式为 $0 \ge 0$），且每个非空纤维 $\mathcal{F}_a$ 保持并闭性（见 `Theorems_46_47_Complete_Proofs.md` §2）。 |
| **$N = 1$（无 `mono` 与 `nwf` 约束）** | 可能 | 当 $N = 1$ 时，`mono` 索引集 $\{0, \dots, N-2\} = \emptyset$，`nwf` 索引集 $\{1, \dots, N-1\} = \emptyset$（$R = 0$），引理 L4.1 的 Abel 求和退化为单一项 $S_0(1) = W_0(1)$，仍然完全成立且已由 `N = 1` 对偶见证认证通过。 |

---

## 6. 完整证明依赖图与 Lean / Arb 形式化核验边界清单

### 6.1 依赖关系总图（Mermaid）

```mermaid
flowchart TD
    %% 基础分析与组合地基
    L11["引理 L1.1 (引理 42A)<br/>NSD 核恒等式与测度积分交换"]
    L12["引理 L1.2 (定理 44)<br/>因果混合耦合 mix(θ) 的 Loewner 单调性"]
    L13["引理 L1.3<br/>并闭集族耦合基本熵不等式"]
    L14["引理 L1.4<br/>F_42(x,y) >= 0 (解析边界 B1-B3 + Arb 内部验证)"]

    T42["定理 42<br/>∑ p_j H_j >= c_42 H(Y)"]

    L11 --> T42
    L12 --> T42
    L13 --> T42
    L14 --> T42

    %% 前置文档已审定定理
    T46["定理 46 (已完证)<br/>随机子集 Bernoulli-NWF 贪心不等式"]
    T47["定理 47 (已完证)<br/>条件纤维推前熵耦合下界 (thm47)"]
    T42 --> T47

    %% 四张连续证书与提升引理
    C14["4 张连续证书 (Arb 区间 + PSD 认证)<br/>Lfl, cs, gt, chi84 的 8 条 [0,1]^2 不等式"]
    L21["引理 L2.1<br/>RLT-余正定提升引理 (B1)-(B4), (B1+4)"]
    C14 --> L21

    %% LP 约束推导
    L31["引理 L3.1<br/>有界性 (H_max^Q), mono, delta, chi"]
    L32["引理 L3.2<br/>sumA 与 sumB 两条耦合约束"]
    L12 --> L32
    L13 --> L32
    L21 --> L32

    %% 弱对偶与全 N 不可行
    L41["引理 L4.1<br/>纯实数算术弱对偶 (Lean 证书格式 D_N)"]
    L42["引理 L4.2<br/>N = 0 情形直接矛盾"]
    L12 --> L42
    L13 --> L42
    L21 --> L42

    L43["引理 L4.3<br/>N >= 1300 精确有理解析连续对偶<br/>(零误差 Fubini E_A=0 + Arb 有限点)"]
    FN["有限情形 1 <= N <= 1299<br/>1299 份有理对偶见证 D_N (纯有理算术)"]
    L41 --> L43
    L41 --> FN

    %% 最终定理 48
    T48["定理 48<br/>max_i p_i > 19159/50000 = 0.383180000"]
    T46 --> T48
    T47 --> T48
    L31 --> T48
    L32 --> T48
    L42 --> T48
    L43 --> T48
    FN --> T48
```

---

### 6.2 需由 Arb / Lean 计算核验的全部数值边界清单（精确仅此 4 处！）

整条证明链中，**除以下 4 处明确有限计算验证外，其余全部为纯符号数学证明**（零未证缺口）：

1. **边界 1（定理 42 内部区域，引理 L1.4 第 3 步）**：  
   在 $[\frac{1}{10000}, \frac{9999}{10000}]^2 \cap \{x \le y\}$ 上验证单条显式二元函数不等式 $F_{42}(x, y) > 0$（其余全部边界已由第 1.4 节 B1–B3 纯解析完证）。
2. **边界 2（四张连续证书，第 2.2 节）**：  
   验证有理化后的 8 个 $45 \times 45$ 对称矩阵 $P_r, S_r \succeq 0$（如 $LDL^\top$ 或 Cholesky / Gershgorin 认证）及 $[0, 1]^2$ 上的 8 条显式函数不等式 $G_{1,r}(x, y) \ge 0$、$G_{2,r}(x, y) \ge 0$（$r \in \{\mathrm{Lfl}, \mathrm{cs}, \mathrm{gt}, \mathrm{chi}\}$）。
3. **边界 3（单点熵上界 + $N \ge 1300$ 连续对偶的有限点不等式，引理 L3.1 & L4.3）**：  
   验证 $h\!\left(\frac{19159}{50000}\right) < \frac{480129}{500000}$，以及第 4.3 节第 5 步中 $C_{B, \mathrm{cont}} > 0$、$u_B(t_{B1}), u_B(t_{B2})$ 端点界、11 个断点 $+$ 至多 8 个驻点处的 $P_{\mathrm{cont}}$ 值和最终余量 $> 0$（仅约 25 个一维初等函数单点求值！）。
4. **边界 4（有限整数 $1 \le N \le 1299$，第 4.4 节）**：  
   验证导出的 1299 份有理对偶见证 $\mathcal{D}_N$ 满足引理 L4.1（连同整数次幂有理界 $(1 - \underline{c}_r)^{m_r} \ge (1 - k_r/N)^N$，**全程纯有理数算术，无需 Arb**！）。
