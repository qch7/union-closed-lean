# Frankl 并闭集猜想 CP19（定理 48）Lean 4 形式化计划

> 说明（2026-12-03 整理仓库时加）：本文件是按时间顺序写的工作日志。其中提到的脚本路径是整理前的扁平布局，现在的对应位置：生成器在 `generators/`，Arb 复核脚本在 `verification/`，证书数据在 `certificates/`，构建脚本在 `lean/scripts/`，其余在 `archive/`。

> 目标：先判断 `max p_i >= 0.38318` 的证明链是否真的成立，再决定是否值得完整形式化。
> 原则：**先陈述、后证明；先便宜的、后昂贵的；每一阶段都有"止损点"。**
> 本机现状：未安装 Lean/elan/lake，需要先装（Phase 0）。

## Phase 0：环境（0.5 天）
- 装 elan，建 `lake new UCFormal math`（Mathlib 依赖），`lake exe cache get`。
- 另拉一份 PFR 项目（teorth/pfr）作为熵库参考（`Mathlib` 本身没有完整的 Shannon 熵/条件熵 API）。
- 约定：全部 `sorry` 用 `-- TODO` 标注，CI 里 `#print axioms` 只允许 `propext, Classical.choice, Quot.sound`。

## Phase 1：纸面证明补全（必做，不做就不进入 Lean）
这是**止损点 1**。要求写出一份人类可读的文档，包含：
1. 四个证书 L_fl, c_s, g_t, chi84 各自是 [0,1]^2 上的**什么函数不等式**（精确陈述，含 λ, θ, t0, delta, Hc 的角色）。
2. `sumA` / `sumB` 两条线性约束如何由这四个证书 + `p_i <= p_lim` + 定理 42/47 **推出**（目前缺失，LP 验证器只检验"这些约束蕴含矛盾"）。
3. 定理 46 的完整证明（尤其：贪心前缀与**随机排列前缀**的 delta 项为何成立）。
4. 定理 47 的完整证明（条件化降熵与 `B` 项的符号/归一化）。
5. 定理 48 的归约：N=0、有限 N、N>=1300 三种情形如何覆盖全体并闭族。

如果 1–5 任何一条写不出来或发现漏洞 → 停止，报告漏洞，不进入 Lean。

## Phase 2：只写陈述，不写证明（1–2 天）
文件 `UCFormal/Statements.lean`，全部 `sorry`。AI 形式化最常见的错误出在这里，必须人工逐行审：
- `UnionClosed (F : Finset (Finset (Fin n)))`：`∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F`。
- 频率 `p i F := (F.filter (i ∈ ·)).card / F.card`，`F` 非空（并建议 `F ≠ {∅}`，对应 |F|>=2 的语义要核对）。
- 均匀分布 `Y` 与熵、条件熵：复用 PFR 的 `entropy` / `condEntropy`，不要自定义。
- 定理 42 / 46 / 47 / 48 的陈述，常数用有理数（如 `383180 / 1000000`）而非浮点。
- 另外加 3 个**sanity lemma**（必须可证）：`F = 幂集` 时 p=1/2；`F = {∅, {0}}` 时 p_0=1/2；陈述对 n=1 退化情形不矛盾。

## Phase 3：证明难度从低到高（逐个止损）
| 顺序 | 模块 | 内容 | 难度 | 备注 |
|---|---|---|---|---|
| 3a | 引理 42A | `K_2(x,y)` 的 NSD 核恒等式（无穷级数） | 中 | Mathlib 有 `Real.logb`、级数，需自己写 `h(x)=binary entropy`（Mathlib 已有 `binEntropy`，先查） |
| 3b | 定理 46 | 次模 + Bernoulli 不等式 + 随机子集平均 | 中 | 纯有限组合，**价值最高**：若这里证不出，整条链作废 |
| 3c | 定理 47 | 条件化降熵 + 排列对称平均 | 中-难 | 依赖 PFR 的条件熵单调性 |
| 3d | 定理 42 | `mix(theta*)` 2 副本 + 熵不等式，常数 0.382885259 | 难 | 与 Moffat 已有 Lean 重叠，**先看能否复用其 `Ceiling.lean`** |
| 3e | Abel 求和 + LP 对偶 | 有限 N 的线性约束矛盾；N>=1300 的解析闭式 | 中 | 纯实数代数；`N<=1299` 的 1299 个实例可用 `norm_num`/`nlinarith`/导出的有理见证 |
| 3f | 四张连续证书 | [0,1]^2 上函数不等式，220 万盒 | **最难** | 见下 |

### 3f 的现实路线（不要试图在 Lean 里跑 220 万盒）
- 用**有理系数的平方和 / 余正定证书**（SOS）替代盒子枚举：让 Python（python-flint/Arb 或 SDP 求解器）产出有理 Gram 矩阵，Lean 用 `Matrix.PosSemidef` 或 `nlinarith/polyrith` 验证。
- 对含 `log` 的 `h(p)`：先用有理多项式上下包络（带可证误差界）把问题化为纯多项式不等式，再证包络本身（Taylor + `Real.log` 的 Mathlib 界）。
- 备选：若 SOS 不可行，用 `Lean` 的 `decide`/`native_decide` 跑 Arb 导出的有理区间——但 `native_decide` 会引入 `Lean.ofReduceBool` 公理，需在报告里明说。
- **止损点 2**：若 3f 的 Phase 1 文档里连"哪个函数不等式"都说不清，则 3f 不可启动。

## Phase 4：独立复核（并行于 Phase 3）
- 用 `python-flint`（Arb 球算术）重做 Stage 0/1/2，替换手工 `nextafter` 垫 ulp 的"区间"。
- 对 LP 约束 `sumA`/`sumB` 在**真实并闭族**（n<=6 全部枚举 + 随机大族）上数值检验它们是否真的成立——这是最便宜的证伪。
- 把 "Quantavane 0.383175260" 的出处找出来，否则声称"超越"没有意义；对比基线应是 Costa–Sadhu 0.38288525。

## Phase 5：交付物与检查
- `lake build` 零错误；`#print axioms main_theorem` 输出只含标准三条公理（或明确列出 `ofReduceBool`）。
- `Statements.lean` 由**另一位人类数学家**审阅，确认陈述忠实于 Frankl 猜想的"并闭族 + 频率"。
- 外部宣称前：把 Phase 1 文档 + Lean 仓库挂出，等待他人复核。

## 时间/风险粗估
| 阶段 | 工作量 | 最可能的失败点 |
|---|---|---|
| 0–2 | ~1 周 | Phase 1 找不到推导（概率不低） |
| 3a–3e | 3–6 周 | 3b/3c 在随机排列步骤出漏洞 |
| 3f | 数周到数月 | 对数函数的有理包络与 SOS 规模 |

## 建议的第一步（最便宜、信息量最大）
1. 写 Phase 4 第二条：在真实族上检验 `sumA`/`sumB`。
2. 同时让 Gemini/Claude 补 Phase 1 的第 2、3 条文档。
这两步不需要装 Lean，就能判断后面的投入值不值。

## 状态更新（2026-12-02，人工审读 Theorems_46_47_Complete_Proofs.md 后）
- Phase 1 第 3、4 条（定理 46、47 的完整证明）：已逐步审读，**未发现漏洞**。
  - 定理 46：本质是"贪心 vs 随机 m 子集"的标准次模论证 + Bernoulli 不等式，只用到 f 的单调性、次模性和贪心增量 > delta。
  - 定理 47：对任意 T 都成立（不依赖贪心），只依赖定理 42 作为黑盒。
  - 文中一处笔误：第 2 步末"减去 t0·ΣH + H(...)"应只减去 t0·ΣH；式 (4) 本身正确。
- Phase 1 第 1、2、5 条（四张证书的精确陈述、sumA/sumB 的推导、N=0 与 N>=1300 的归约）：**仍缺失**，是当前唯一的主要缺口。
- 3b（定理 46）、3c（定理 47）可提前启动 Lean 形式化，它们独立于缺失部分。

## 状态更新（Lean 工程已建立）
- 环境：Lean 4.36.0 + Mathlib v4.36.0（通过 elan 安装）；工程在 `lean/`（`lake build` 可用）。
  - 注意：elan 自带下载器在代理下会因证书吊销检查失败，需用 `curl --ssl-no-revoke` 手动下载工具链，详见会话记录。
- `lean/UCFormal/Thm46.lean`：定理 46 的**抽象版**已形式化并通过编译，**0 个 sorry**，`#print axioms` 只含 propext / Classical.choice / Quot.sound。
  - 抽象版的假设：f 是归一化、单调、次模的集合函数；T 由阈值贪心链给出；F_m 取为 T 的所有 m 子集上 f 的平均。
  - **尚未形式化**：(a) 熵满足这三条性质；(b) F_m = Σ_{j<m} h_j（随机排列前缀的链式法则）。这两步是接上"真实熵"的桥。
- `lean/UCFormal/Statements.lean`：并闭、频率、Frankl 猜想、Thm48Claim 的定义已编译；两个 sanity lemma（freq_univ、freq_pair）仍是 sorry。
- 下一步：定理 47 的抽象版；等 Gemini 交付 `Theorem48_Blueprint.md`（请求见 GEMINI_REQUEST.md）。

## 状态更新（Gemini 交付 Theorem48_Blueprint.md 之后）
**人工审读结论**：蓝图的数学骨架逐步核对后未发现逻辑漏洞（L1.1 核恒等式、L1.2 Schur 积论证、L1.3、定理 42 的凸组合、
B1–B3 边界区、L2.1 的 (★) 与 B1–B4、L3.2 的 sumA/sumB（含 Jensen）、L4.1 弱对偶 Abel 求和、L4.2、5.2 归约、
L4.3 中 A/B/NWF 三项的误差分析）。之前提出的两个疑点（定理 46 的随机前缀、定理 47 的 t0 方向）早已撤回。

**独立数值复核**（均为浮点采样，不是证明；脚本在项目根目录）：
- `indep_check_certs.py`：按蓝图定义重写 e_lin/e_psd，8 条函数不等式在 2759x2759 网格（760 万点）上 0 个负值；
  负对照（把常数放宽 30%）会在 4.7 万~75 万个点上失败，说明检验有约束力。
- `indep_check_lp.py`：按蓝图 3.4 节自建 LP，24 个 N（1…1500，含 149、1299、1300）的最优 t* 全部 > 0。
- `indep_check_f42.py`：F42 在整个 [0,1]^2 上无负值，内部最小值出现在对角线 (0.309,0.309) 附近。

**Lean 形式化的现实分层**：
- A 层（纯组合/实数算术，可完成）：定理 46 ✓；定理 47 抽象版；L4.1 弱对偶；L4.2；5.2 的归约；N<=1299 的有理见证（norm_num）。
- B 层（分析/测度，工作量中等）：L1.1 级数恒等式；L1.2 Loewner；L2.1（有限支集测度，退化为有限和）；L4.3 的 Riemann 和与 P_cont 极小值；熵的次模性（Mathlib 无现成 API）。
- C 层（重数值，Lean 内直接做代价极高）：F42 内部区域；8 条 45x45 证书不等式。
  现实方案：在 Lean 中证明**条件定理** `thm48_of_numerics`（把 C 层写成一个命名的 Prop 结构 `NumericCerts` 作为假设），
  C 层另由 Arb 区间算术在 Lean 外认证；报告时必须明说"Lean 核验的是条件定理，数值部分未在 Lean 内核验"。

## 状态更新（Arb 严格复核，python-flint 0.9.0）
脚本均在项目根目录，输入为精确有理数，结果为球算术严格界：
- `arb_stage1_finiteN.py`：对 N=1…1299 逐个按 L4.1 的证书格式检验，**0 个失败**（1202 个用蓝图解析对偶，97 个用 LP 见证兜底，
  LP 只提供候选，不被信任）；最小认证余量 +1.976e-8（N=105）。N=1301…20000 抽查余量约 +1.7e-6…+1.9e-6。
  另严格验证 h(19159/50000)=0.960257028550888… < 480129/500000（余量 9.7145e-7）。
- `arb_stage2_f42.py`：F42 在 [9.5e-5, 1-9.5e-5]^2 ∩ {x<=y} 上 **严格 > 0**（中心形式 + 自适应二分，116,284 个盒子，最深 17 层）；
  B1、B2、B3 三个解析常数严格为正（0.27084144 / 0.0010881514 / 0.52181963）。
  负对照：c42 仅增大 1e-9（0.382885260）即失败，说明验证器分辨率足够。
- `arb_stage3_cont.py`：N>=1300 的连续对偶有限点不等式全部严格成立：C_B,cont >= 2.19452e-9；min P_cont >= -5.6426018e-6（凸性+切线下界）；
  最终余量 +9.1200032e-7（E_A=0）与 +1.9440238e-7（保守 E_A），与蓝图数值一致。
- `arb_stage4_psd.py`：8 个 45x45 矩阵 P_r、S_r 的半正定性（Arb Cholesky，最小主元 >= 1.8e-10）及 w_r、v_r 非负性，严格通过。

**尚未严格验证**：8 条 [0,1]^2 点态函数不等式 G1_r, G2_r >= 0。它们目前只有我的浮点网格采样（760 万点，0 个负值，且有负对照）
和 Gemini 原验证器（手工 nextafter 垫 ulp，非真区间库）的结论。严格化需要：分段基函数的自动微分 + 角区 [0,eps]^2 的解析处理（h 在 0 处导数无穷）。

## 状态更新（Arb 点态验证 `arb_stage5_pointwise.py`）
**严格通过**：8 条不等式 G1_r、G2_r >= 0 在内部区域 **[g_1, g_43]^2 = [0.002, 0.999]^2**（单元 1…42）上，
共 33,150,000+ 个盒子全部认证，0 个未决（每条不等式的盒子数：Lfl 3.9M/5.3M，chi 0.5M/0.7M，cs 14.6M/18.4M，gt 0.56M/0.46M，认证 + 区域外丢弃）。
方法：按单元对分段、forward-mode AD + 中心形式（球算术，128 bit）；对角单元用 (x, d=y-x) 坐标处理 max；函数用蓝图的精确有理参数与精确有理节点，
与独立浮点实现在 480 个随机点上相差 <= 5e-15（`arb_stage5_selftest.py`）。
负对照：把 L_fl 缩小 30% 后，Lfl G2 在内部区域出现 1.35M 个未决盒子（验证失败），说明验证有分辨力。

**未覆盖（需要单独的解析处理，我没有做）**：
- 左条带 x < 0.002（单元 0）与右条带 y > 0.999（单元 43），含 x=0 边、y=1 边；
- 三个角点 (0,0)、(0,1)、(1,1) 附近。G 在这些地方不恒为 0（边上余量 3e-8…3e-12），但到角点趋于 0。
原因：h 在 0、1 处导数无穷，AD 的梯度包络出现 NaN；各向同性二分使边缘盒子数指数增长（每个边缘单元对顶满 200 万盒预算）。
可行路线：(a) 对单元 0 用 tau=sqrt(h(x)/h(g1)) 为变量（此时 G 关于 tau 有界光滑）；(b) 对单元 43 用 sigma=sqrt(h(y)/h(g43))，并给 h(1-kappa*v)
这类 (∞×0) 乘积写专门的导数界；(c) 各向异性二分（按误差贡献选轴）；(d) 角点用渐近展开手算。

## 状态更新（Arb 点态验证：边带与角点也已覆盖，最终版代码全量重跑）
8 条不等式 G1_r, G2_r >= 0 在 **整个 [0,1]^2** 上已被 Arb 严格验证（对称性只验 x<=y）。990 个单元对（44*45/2）的覆盖：
- 内部 903 个（单元 1…42）：`arb_stage5_pointwise.py interior`，约 3300 万个盒子，0 个未决。
- 边带 85 个（(0,j) j=1..43；(i,43) i=1..42，含角点单元对 (0,43)）：`arb_stage6_strips.py`，0 个未决。
  方法：x=0 边用 tau=sqrt(h(x)/h(g1)) 为参数（对 x 取参数球，只对 y 做 AD）；y=1 边把 G 精确分解为
  c(x) + sum_k a_k(x) f_k(v)（f_k 非负单调：h(v), v, v h(v), h(kappa v), h((1-x)v)），用
  h(cv)>=c h(v)、h(cv)<=h(v)、v<=h(v)/log2(1/v1)、v h(v)<=v1 h(v) 给出 >= c + min(0,B) h(v1)；
  c(x) 在单元 0 中是 tau 的精确二次多项式（A=B=0 精确为 0，C>0），角点 (0,1) 靠它 + B>0 证明。
- 对角角点 2 个 ((0,0),(43,43))：`arb_stage7_corners.py`，16/16 通过。
  方法：用 h(a+b)>=h(a)+h(b)-(a+b)h(a/(a+b))-ab/((1-a-b)ln2)、h(cx)>=c h(x)、z<=h(z)/L 等初等不等式把 G
  从下方界成关于 tau/sigma 的双二次多项式，再对 Phi = s^2 psi(t,s) 在 [0,1]^2 上验证 psi>0（低阶项用 AD 精确提取）。
自检：Arb 函数与独立浮点实现一致（<=5e-15）；tau/Ly 模式与原函数逐点一致（~1e-39）；多项式结构在 96 个额外点上吻合（2e-48）。
负对照：L_fl x0.7、lambda=0.83、P x1e6 都会让对应不等式验证失败。

**仍需注意（这不是对整条证明的最终背书）**：
1. 验证对象是蓝图 2.2 节定义的函数（精确有理参数、精确有理节点、npz 中的精确二进制矩阵），不是 Gemini 原验证器的代码。
2. 条带与角点的若干初等不等式是我手工推出的，应由人审阅（尤其 h(a+b) 两项熵下界、c(x) 的多项式结构、x<=y 对称性归约）。

**勘误（2026-12-03 审查）**：上面 (0,0) 角点最初用的引理 h(a+b)>=h(a)+h(b)-(a+b)h(a/(a+b)) 是**错的**。
理由“u(z)=(1-z)ln(1/(1-z)) 凸”不成立：u''=-1/(1-z)<0，u 是凹的，所以 u(a)+u(b)-u(a+b) >= 0，原不等式反向，
缺口约 ab/ln2（a=b=1e-3 时为 -1.44e-6）。正确形式（比特）：
  h(a+b) >= h(a)+h(b)-(a+b)h(a/(a+b)) - ab/((1-a-b)ln2)，因为 u(a)+u(b)-u(a+b) = ∫_0^a∫_0^b ds dt/(1-s-t) <= ab/(1-a-b)。
在角点中 ab = kappa x y <= kappa (h(g1)/L1)^2 t^2 s^4，故从 psi 中再减去 E t^2 s^2，E = coef kappa h(g1)^2/(L1^2 (1-2g1) ln2) ≈ 6.5e-6。
`arb_stage7_corners.py` 已按此修正，8 条 (0,0) 不等式与 8 条 (43,43) 不等式在修正后仍全部通过（(43,43) 未用该引理，不受影响）。
F42 的边界区 B1–B3 与 stage 6 边带的放缩已逐行复核，未发现问题。
3. 验证器本身（自动微分、中心形式、ball 比较语义）没有形式化；Lean 内核没有参与这些数值验证。

## 状态更新（Lean 骨架：弱对偶已证，条件定理已搭好）
`lean/` 全工程 `lake build UCFormal` 通过。文件与状态：
- `Thm46.lean`：定理 46 抽象版，0 sorry。
- `Abel.lean`、`Dual.lean`、`DualProof.lean`：约束系统 `Feas`、证书 `Cert/Valid`、**弱对偶 `infeasible_of_cert`（0 sorry，只用 propext/choice/Quot.sound）**。
- `CertLemmas.lean`：`c_le_cN`：由整数幂不等式 (1-k/N)^N <= (1-c)^m 推出 c <= c_N(m,k)（蓝图 4.4）。
- `Params.lean`：固定有理参数 `par`。
- `Inst.lean`（`gen_lean_certs.py` 生成）：**N=1…8 的有理对偶证书由 `norm_num` 验证，得到 `noFeas_N : ¬ ∃ h q r B, Feas par N h q r B`**，公理干净。
- `Skeleton.lean`：条件定理 `thm48_of_numerics (hD : DualCerts) (hF42 : F42Nonneg) (hPt : PointwiseCerts) : Thm48Claim`，
  已由 `noFeasible_of_dual` 与 `exists_feasible` 推出；**唯一的实质 sorry 是 `exists_feasible`**
  （从并闭族构造 P_N 的实数可行点：熵的次模性、定理 42/46/47、引理 L2.1、L3.2 全在这里）。
- `Statements.lean`：2 个 sanity lemma 仍是 sorry（freq_univ、freq_pair）。
`#print axioms thm48_of_numerics` 含 `sorryAx`（预期，来自 exists_feasible）。

待办（由易到难）：
1. N=9…1299 的证书：`norm_num`+`interval_cases` 对大 N 太慢，需改为"反射式检验器"（在 ℚ 上写可计算的 checker，证明 checker=true → Valid，再对每个 N 用 `decide`/`rfl`）。
2. N>=1300 的解析族：Riemann 和、P_cont 的最小值（蓝图 4.3），需分析引理。
3. `exists_feasible`：熵的定义与 Shannon 次模性（Mathlib 无现成 API，可参考 PFR）、定理 46 与熵的衔接 (F_m = Σ_{j<m} h_j)、定理 47、L1.1–L1.3、L2.1、L3.2。
4. `F42Nonneg`、`PointwiseCerts` 目前只在 Lean 外由 Arb 验证。

## 状态更新（反射式检验器）
- `lean/UCFormal/Reflect.lean`：`QCert`（有理证书数据）、可计算判定谓词 `QCert.Ok C N`（全部在 ℚ 上，可由内核 `decide +kernel` 判定）、
  带累加器的单次循环 `go` 及其正确性 `go_sound`（M_le 的 N 个前缀和一次循环完成，O(N·R)）。
- `lean/UCFormal/ReflectSound.lean`：`ok_sound : C.Ok N → (C.ofQ N).Valid`，`noFeas_of_ok : C.Ok N → ¬ ∃ h q r B, Feas par N h q r B`。0 sorry，公理干净（不含 ofReduceBool）。
- 实例（`gen_reflect_certs.py` 生成，数据不受信，内核重检）：`RInst1.lean`（N=1…12）、`RInstN100.lean`、`RInstN300.lean`、`RInstN1299.lean`，
  各自得到 `noFeasN : ¬ ∃ h q r B, Feas par N h q r B`。
- 耗时：N=1299 的 `decide +kernel` 约 74 秒（解析/展开仅 0.65 秒）。瓶颈是 `List.getD` 按下标取数导致 O(N^2)。
- 下一步（扩展到所有 120<=N<=1299）：把 uA、uB 改成函数（闭式：uA 阶梯函数；uB 用有理分段线性下近似，凹函数的弦在函数下方，误差约 1e-9 远小于余量 1e-6），
  nu 固定，m、k 由整数除法给出，c̲ 与 M 每个 N 一项的小表。预计内核耗时降到每个 N 约 1–3 秒；N<120 用 LP 见证的列表数据。
  N>=1300 仍需蓝图 4.3 的解析引理（Riemann 和、P_cont 最小值）。

## 状态更新（开始 exists_feasible：熵基础与装配完成）
**新证明（0 sorry，公理干净）**：
- `Entropy.lean`：均匀分布下联合熵 `Ent F S = (1/|F|) Σ_A log(|F|/cls_S(A))`（`jointEnt` 为比特版）；`Ent_empty`、`Ent_mono`、`Ent_nonneg`。
- `Ratio.lean`：抽象计数不等式 `ratio_sum_le`：Σ_a cn2_S·cn1_U / (cn1_S·cn2_U) <= |F|（分层分组求和 `T_le`）。
- `EntropySubmod.lean`：**强次可加性 `Ent_submod`** 与 **`submod_jointEnt : Submod (jointEnt F)`**（即定理 46 抽象版所需的全部假设）。
- `Chain.lean`：双重计数 `sum_pairs`，链式法则 `avgSub_succ : avgSub f T (m+1) = avgSub f T m + condAvg f T m`。
- `Thm46Ent.lean`：`avgSub_eq_sum`、**`thm46_entropy`**（定理 46 对真实 Shannon 熵，含 F_m = Σ_{i<m} h_i）。
**装配**（`Assembly.lean`）：`feasible_of_greedy` / `exists_feasible'` 已证明（模下列 6 个子引理）：其中
h_k、q_k、r_k、B 的非负性、`delta`（由 gain_sum + Σ h = H(A_T)）、`nwf`（由 thm46_entropy）、`chi` 都是真证明。
`Skeleton.exists_feasible` 不再是独立 sorry，而是调用 `exists_feasible'`。
**剩余 6 个 sorry 子引理（精确陈述在 Assembly.lean）及难度**：
1. `exists_greedy`（阈值贪心宇宙存在）：易–中。
2. `condAvg_antitone`（h_k 单调递减，蓝图 L3.1(2)）：中（对 (S,e,e') 的双重计数 + 次模性）。
3. `condAvg_le_Hmax`（h_k <= h(p_lim) < Hmax，L3.1(1)）：中（H(A_e)=hb(freq e)、hb 在 [0,1/2] 单调、h(p_lim) 的数值界）。
4. `thm47_entropy`（定理 47）：难（需熵版定理 42 作用于纤维、条件熵的链式展开、对置换求平均）。
5. `sums_entropy`（sumA、sumB，引理 L3.2）：最难（mix(θ) 因果耦合、Loewner/Schur、核恒等式 L1.1、L1.3、提升引理 L2.1、8 条点态不等式的显式陈述、Jensen）。
6. `greedy_empty_false`（N=0，引理 L4.2）：中（是 5 的退化情形）。
另需：`thm42_entropy`（引理 L1.1–L1.4 与定理 42）作为 4、5 的共同基础。
`#print axioms thm48_of_numerics` 仍含 sorryAx，来自这 6 个子引理。

---

## 状态更新（继续 exists_feasible：6 个 sorry → 3 个）

**本轮新证（0 sorry，公理仅 propext / Classical.choice / Quot.sound，`lake build UCFormal UCFormal.Check` 18306 jobs 通过）**

| 文件 | 内容 |
|---|---|
| `GreedyExist.lean` | `exists_greedy_generic`：阈值贪心宇宙存在（全局 argmax 递归，`GoodPre` 不变量，长度 ≤ \|ι\| 终止）。`Assembly.exists_greedy` 现需 `0 < n`（n=0 时不存在 `ℕ → Fin 0`），由 `\|F\| ≥ 2` 推出。 |
| `CondAnti.lean` | `condAvg_antitone`（L3.1(2)）：`sum_sum_erase` 重索引 + 逐 e 的 `sum_anti_step`（复用 `sum_pairs`）。 |
| `HbBound.lean` | `binEntropy_lim_lt`：`h(19159/50000) < 480129/500000`（余量仅 ≈ 9.7e-7 比特），用 atanh 级数 + 几何尾项界（K=10 / K=7 项）严格证明。 |
| `SingleEnt.lean` | `Ent_single`、`jointEnt_single = hb(freq)`、`condAvg_le_of_single`、`condAvg_le_Hmax`（L3.1(1)），用 Mathlib `binEntropy_strictMonoOn`。 |
| `Statements.lean` | `freq_univ`、`freq_pair` 两个健全性引理已证。 |

**仍为 sorry 的只剩 3 个（均在 `Assembly.lean`）**：`thm47_entropy`、`sums_entropy`、`greedy_empty_false`。
它们有同一个共同地基：**定理 42 的熵版 `thm42_entropy`**（L1.1 级数核恒等式 + L1.2 mix(θ) 因果耦合的 Loewner/Schur 单调性 +
L1.3 耦合熵不等式 + L1.4 的 `F42Nonneg`，后者按设计保持为 Arb 验证的假设）。需要的新基础设施：
1. 一般有限分布上的 Shannon 熵框架（条件熵、链式法则、条件化降熵、`H ≤ log|supp|`）；当前 `Entropy.lean` 只覆盖「均匀分布在 F 上的坐标子集联合熵」；
2. `mix(θ)` 作为 `Fin n` 步马尔可夫链的显式构造 + 边际为均匀分布的证明；
3. Schur 乘积定理 / Kronecker 积保半正定（查 Mathlib `Matrix.PosSemidef` 是否有现成的 hadamard），对前缀数归纳得 `J_θ ⪰ J_0 ⪰ 0`；
4. L1.1 级数恒等式（Mercator + 裂项）及其离散测度版本；
之后 `greedy_empty_false`（N=0：所有单坐标熵 ≤ 0.3 ⇒ p_j ≤ 0.07，与 Σ p_j H_j ≥ c42 H 矛盾）最容易，`thm47_entropy`（纤维条件化再用 thm42）次之，`sums_entropy`（L2.1 提升引理 + 8 个点态不等式 `PointwiseCerts`）最难。

**诚实边界**：`thm48_of_numerics` 仍含 `sorryAx`（上述 3 个）；`DualCerts`（N ≥ 1300 解析族及 120 ≤ N ≤ 1299 的并行内核检查尚未做）、`F42Nonneg`、`PointwiseCerts` 仍是 Lean 外 Arb 验证的假设。

---

## 状态更新（熵版定理 42 `thm42_core` 完成）

**已证（0 sorry，公理仅 propext / Classical.choice / Quot.sound；`lake build UCFormal UCFormal.Check` 18322 jobs 通过）**

```
thm42_core (hF42 : F42Nonneg) (hF : F.Nonempty) (hU : UnionClosed F) (hj : InjOn j (range n)) :
  par.c42 * jointEnt F univ ≤ Σ_{k<n} freq F (j k) * (jointEnt F (T j (k+1)) - jointEnt F (T j k))
```
唯一的额外假设是 L1.4 的数值事实 `F42Nonneg`（Arb 外部验证）。

| 文件 | 内容 |
|---|---|
| `MinKer.lean`（子代理） | `minKer_form`：核 min(x,y)−xy 在 [0,1] 有限点集上半正定（积分/方差证明） |
| `K2Series.lean`（子代理） | `K2_hasSum`：L1.1 的级数恒等式 −ln2·K₂ = Σ_{m≥2} f_m(x)f_m(y)/(m(m−1))，含边界情形 |
| `CoupleDef.lean` | 因果混合耦合 mix(θ) 作为「前缀对」上的马尔可夫链：`cnt/xr/pr`、一步核 `Tk`（= 独立 + θ·κ·s·s）、`W`、支撑、非负、`step_expand`（一步展开）、`W_mass`（总质量 1） |
| `Loewner.lean` | L1.2 / 定理 44：`loewner`，对一切 φ：0 ≤ Q^θ_k(φ)，Q^0_k(φ) ≤ Q^θ_k(φ)。用 Mathlib 的 Schur 乘积定理 `Matrix.PosSemidef.hadamard` + `MinKer` |
| `EntStep.lean` | `log_sum_step`（二元熵凹性 ⇒ 拆分增益 ≥ Σ w h(r)）、`ent_le_log_card` |
| `UniChain.lean` | `W_zero_eq`（θ=0 时 W = π⊗π）、`Ent_eq_sum`、`Ent_step`（熵一步增量 = Σπ(a)h(x(a))）、`pr_sum`、`pr_xr_sum`（Σπx = p_e） |
| `ZChain.lean` | L1.3：`Hz_step`、`W_pos_support`、`qz_support`（Z = A∨B ∈ F）、`coupling_bound`：Σ_k Σ W h(r_θ) ≤ log\|F\| |
| `Thm42Ent.lean` | `K2_sum_le`（∬K₂dJ_θ ≤ ∬K₂d(μ⊗μ)）、`jointEnt_step`、`S0_decomp`、`coupling_bits`、**`thm42_core`** |
| `Numerics.lean` | `PointwiseCerts` 不再是 opaque：改为 4 张证书（Lfl/cs/gt/chi）的显式存在性陈述（PSD 核 P,S、φ,w,v 与 G1,G2 ≥ 0），Arb 验证的具体 45×45 数据是其实例 |

**仍为 sorry 的 3 个（`Assembly.lean`）及剩余工作**

1. 通用基础：`W` 的边缘性质 Σ_b W^θ_k(a,b)=π(a)（对 W_mass 的推广）；`qTerm`/`Ψ_k` 与 Σ_a π(a)(x_a−t0)_+h(x_a) 的等同。
2. **提升引理 L2.1**：由 `loewner` + 边缘 + `PointwiseCerts` 得到 (B1)(B2)(B3)(B1+4) 逐步下界 E_k ≥ …（Q_r 积分化，PSD 核对 W−π⊗π 取迹内积 ≥ 0，用 `psd_form` + `PosSemidef.hadamard` 以 c=1）。
3. **随机排序平均**：对 N! 个排序取平均 ⇔ `condAvg`/`qAvg` 的 (S,e)-平均（递归「最后一个元素」分解 + 双重计数，类似 `sum_sum_erase`）。
4. `greedy_empty_false`（N=0，直接用 B3 + 链式法则，无需平均，最容易）；`thm47_entropy`（纤维 F_a 并闭 + `thm42_core` + 排序平均）；`sums_entropy`（B2/B3、B1+4/B3 + 尾部链式法则 + Jensen）。

---

## 状态更新（L2.1 提升引理完成；sorry 3 → 2）

`lake build UCFormal UCFormal.Check`（18328 jobs）通过；下列全部 0 sorry，公理仅 propext / Classical.choice / Quot.sound。

| 文件 | 内容 |
|---|---|
| `Lift.lean` | **L2.1 抽象形式**。`LiftData`：点 xv∈[0,1]、权重 pw、对称非负耦合 Wt（边缘 = pw，Wt−pw⊗pw 半正定，Σpw·xv ≤ p_lim）。`psdKernel_form`、`psd_pair`（Schur 乘积定理 `Matrix.PosSemidef.hadamard` 配对）、`core`（⋆）、`B1`、`B2`、`B3`、`B4`、`B14`（对四张证书 `CertLfl/Cs/Gt/Chi` 的单步盈余下界） |
| `ChainLift.lean` | 实例化到混合耦合链：`W_marg`（W 的边缘 = π_k）、`chainLift`、`EE`（单步盈余）、`HH`/`PP`、`EE_B1/B2/B3/B14`、**`sum_EE_nonpos`**（根不等式 (3.1)：Σ_{k<n} EE_k ≤ 0）、`qTerm_eq`（qTerm = Σ_a π(a)ψ_{t0}(x_a)，连接 q_k） |
| `Assembly.lean` / `Assembly2.lean` | 拆分：前者放定义与已证事实，后者放组装与剩余子引理（避免与 ChainLift 循环依赖） |
| `Assembly2.greedy_empty_false` | **L4.2（N=0）已证**：任取一个坐标排序，每层 HH_k ≤ δ（次模性 + 停止规则），用 `EE_B3` 与 `sum_EE_nonpos` 得 g_t·H(A) ≤ 0，与 H(A)=log₂|F|>0 矛盾 |

**还剩 2 个 sorry（`Assembly2.lean`）**：`thm47_entropy`、`sums_entropy`。二者共同缺的是「随机排序平均」引理：
对 T 的全体排序 π 取平均，把 Σ_π[f(前缀集 π(≤k), 元素 π(k+1))] 换成 `condAvg`/`qAvg` 的 (S,e)-平均（每个 (S,e)，S∈C(T,k)、e∈T\S 对应 k!·(N−k−1)! 个排序）；并需把 T 之外的坐标接在后面构成完整排序（尾部 HH ≤ δ 由次模性 + `GreedyStop`）。
- `sums_entropy`：对每个排序 σ=(π(T), 尾部)：头部用 `EE_B2` / `EE_B14`，尾部用 `EE_B3`，`sum_EE_nonpos` 给 Σ ≤ 0；再平均 + Jensen（对 max(·−H_c,0)）。HH_k 的排序平均 = `condAvg`，PP_k 的 = `qAvg`（用 `qTerm_eq`）。
- `thm47_entropy`：纤维 F_a（并闭，`thm42_core` 的输入）+ 同一个排序平均。

**诚实边界**：`thm48_of_numerics` 仍含 `sorryAx`（上述 2 个）；`DualCerts`、`F42Nonneg`、`PointwiseCerts` 仍是 Lean 外 Arb 验证的假设。

---

## 状态更新（排序平均完成：工程内 0 个 sorry）

`lake build UCFormal UCFormal.Check`（18336 jobs）通过，**全工程 `declaration uses sorry` 计数为 0**。
`#print axioms UCFormal.thm48_of_numerics` = `[propext, Classical.choice, Quot.sound]`。

```
thm48_of_numerics : DualCerts → F42Nonneg → PointwiseCerts → Thm48Claim
```
即 Lean 已内核验证：**只要这三个假设成立，定理 48（max p_i ≥ 0.38318）成立**。三个假设仍是 Lean 外由 Arb 验证的命题。

| 文件 | 内容 |
|---|---|
| `OrdAvg.lean` | `avgPair`（(S,e) 平均，= condAvg/qAvg 的形状）、`avg_le_of_orderings`（若对 T 的每个排序 Σ_k g(前缀,j_k) ≤ c，则 Σ_k avgPair ≤ c；对 \|T\| 归纳、剥离首元素，**不用排列计数**）、`avgPair` 线性/单调、`extend_to` / `exists_order_chain`（偏序列扩展为全序，前缀为 S ⊆ T） |
| `SumsEnt.lean` | `per_order`（对排序 jo 扩展为全序 j'：头部用 EE_B2/EE_B14、尾部用 EE_B3，加根不等式）、**`sums_entropy`**（sumA、sumB；Jensen 用 `avgPair_max_ge`） |
| `Fibre.lean` | 纤维 `fib F S a`：并闭、`freq_fib = xr`、S 内坐标熵为 0、条件熵链式法则 `chain_bits`：Σ_a π_S(a)·H(fib a;P)=H(F;P)−H(F;S) |
| `Thm47.lean` | `prefix_ineq`（对每个 S⊆T'：对每个纤维用 `thm42_core`，再对 a 加权求和）、**`thm47_entropy`**（对 S∈C(T',k) 平均；注意它也不需要排列，只需前缀集合）。现带参数 `hF42` |
| `Assembly2.lean` | `sums_entropy`/`thm47_entropy` 的 sorry 桩已删除，改为引用上述文件 |

**可信度边界（诚实）**
1. `DualCerts`：Lean 内核仅验证了 N=1..12、100、300、1299 的证书（`noFeas_*`），其余 N 的证书（120≤N≤1299 的其余值、N≥1300 的解析族）**仍未在 Lean 中形式化**，目前是 Arb 在 Lean 外验证的假设。
2. `F42Nonneg`（L1.4）、`PointwiseCerts`（四张连续证书的 8 条逐点不等式 + PSD 矩阵）同样是 Arb 验证的假设；Arb 脚本中手推的初等不等式尚无人工审阅，验证器本身也没有形式化。
3. `Statements.lean` 的 `Thm48Claim`、`freq`、`UnionClosed` 等定义需要人工核对其忠实性。
4. 原始证明链（Gemini 蓝图）的数学内容已被 Lean 检查了「条件推理」部分，但引用 Quantavane 0.383175260 的对比未能核实。

---

## 状态更新（DualCerts：N=1..1299 全部内核验证）

`lake build UCFormal UCFormal.Check`（18446 jobs）通过，无 sorry，公理仅三标准公理。

- `ReflectFast.lean`：快速反射检查器 `Ok2`（线性时间；列表顺序遍历取代 `getD`；调和权 1/(N−i) 改用 10^30 分母的定向舍入 `invLo/invHi`，因 u_k ≥ 0、c42−t0 > 0、1−c42 > 0 保证方向正确）。`ok2_sound : C.Ok2 N → (ofQ C N).Valid`。N=1299 单个内核检查约 11 秒（旧检查器 >74 秒）。
- 数据：`gen_reflect2.py`（见证数据不受信，Python 先用同样舍入精确复核）+ `gen_all_dual.py` 生成 52 个分块 `DualC_a_b.lean`（每块 25 个 N，数据用 `List.replicate` 游程压缩，共约 9 MB），每个 N 一条 `decide +kernel`。注意 lake 同时跑太多 lean 进程会出现读取 Mathlib .olean 失败，需分批（每批 6 个）构建。
- `DualAll.lean`：`ok2_all : ∀ N, 1 ≤ N → N ≤ 1299 → ∃ C, C.Ok2 N`。
- `DualFinal.lean`：`dualCerts_le`（N ≤ 1299 的 Cert.Valid），`DualCertsTail := ∀ N ≥ 1300, ∃ C, C.Valid`，`dualCerts_of_tail`，**`thm48_of_tail : DualCertsTail → F42Nonneg → PointwiseCerts → Thm48Claim`**。

**剩余假设**：`DualCertsTail`（N ≥ 1300，需形式化蓝图 4.3 的解析族：uA 阶梯、uB 含对数、nwf 的 Riemann 和误差，对一般 N 证 C_B ≥ 0、前缀和下界 M、margin > 0），`F42Nonneg`，`PointwiseCerts`。

---

## 状态更新（N≥1300 解析族完成：DualCerts 对全部 N≥1 成立）

`lake build UCFormal UCFormal.Check`（18462 jobs）通过，**0 个 sorry，公理仅 propext / Classical.choice / Quot.sound**。

```
dualCerts_all : DualCerts
thm48_of_arb  : F42Nonneg → PointwiseCerts → Thm48Claim
```
定理 48 现在只依赖两条 Lean 外由 Arb 验证的数值命题：`F42Nonneg`（L1.4）与 `PointwiseCerts`（四张连续证书的逐点不等式 + PSD 数据）。

N≥1300 的证明（蓝图 4.3，全部在 Lean 内，无积分/对数以外的外部数据）：
| 文件 | 内容 |
|---|---|
| `TailLog.lean` / `TailNum.lean` | `Real.log q` 的有理上下界（atanh 级数 + 几何尾项；`gen_tail_num.py` 生成，norm_num 验证） |
| `TailDef.lean` | 常数与定义：ub、uAt、ν_r、ĉ_r、m_r、k_r、aLB |
| `TailA.lean`（子代理） | `A_lower`：Fubini + 调和和 ≤ log，零误差 E_A=0 |
| `TailB.lean`（子代理） | ub 单调、`Bint` 分段闭式、`B_lower`、`Const_upper`（Mathlib 区间积分） |
| `TailC.lean`（子代理） | NWF：`chat_le_cN`（整数幂不等式 b^600 ≤ β^cy，需 `exponentiation.threshold 1000`）、`nwf_lower` |
| `TailG.lean` | 10 段切线下界：`G_ge : Mc ≤ Gf t`（`gen_tail_g.py`，对 ln(1−t) 用切线不等式 (1−t)ln(1−t) ≥ (1−t)ℓ − (t−a)） |
| `TailCert.lean` | `tailCert N`、`tailCert_valid`、`dualCertsTail_proof` |
| `DualFinal.lean` | `dualCerts_all`、**`thm48_of_arb`** |
证明里用的是 ĉ_r = 与 N 无关的有理常数（由 (1−x+1/1300)^{1/y} 给出）而非 c_N 本身，净余量 +9.13×10⁻⁷ > 0（`tail_model.py` / `tail_pieces.py` 数值预演）。

**剩余可信度边界**：`F42Nonneg`、`PointwiseCerts` 仍由 Arb 脚本验证（验证器未形式化；脚本中手推的初等不等式未经人工审阅）；`Statements.lean` 中 `Thm48Claim`/`freq`/`UnionClosed` 的忠实性需人工核对；Quantavane 对比数字未能核实。

---

## 交叉核对：Lean 的 `PointwiseCerts` 定义 vs Arb 脚本（crosscheck_lean_defs.py）

- 逐行对照 `Numerics.lean` 与 `arb_stage5_pointwise.py` 的 G1、Q、G2(Lfl/cs/gt/chi)：常数（209/250、4/25、19159/50000、83/250、3/10、21/25、33083/5·10⁷、94691/2·10⁶、152303/10⁷、36061/2·10⁶）与公式结构一致；ψ=(x−t0)₊h(x) 与脚本 cell≥19 的写法等价。
- 独立重写的 mpmath 求值器（按 Lean 文本 + 蓝图 e_lin/e_psd 基 + npz 数据）与 Arb 脚本 `G_value` 在 1200 个点（含贴近 0、1、网格节点、对角线）× 4 证书 × G1/G2 = 9600 个值上逐点一致，最大差 4.5×10⁻³⁵；对 Lean 文本版故意把 p_lim 扰动 10⁻⁶ 时被立即检出（负对照）。
- 数据侧条件：P、S 对称、w、v ≥ 0 已再核（精确相等/逐项）；PSD 仍依赖 arb_stage4_psd（此处只做了数值特征值抽查）。
- 这只证明「Lean 里陈述的命题 = Arb 实际检查的函数」，不额外证明 Arb 脚本的边带/角区手推不等式正确。
- 同日：子代理完成 `F42Bdry.lean`（`F42_symm`、`F42_bdry`：x≤1e-4 或 y≥1−1e-4 的边界区 B1–B3，0 sorry）。F42Nonneg 剩余的只有内部 [1e-4,1−1e-4]² 的区间算术（Arb 已通过；Lean 内尚未做）。

---

## 更正（另一会话的独立复核发现的问题，已复现）

- `arb_stage7_corners.py` 的 (0,0) 对角角区用了初等不等式 h(a+b) ≥ h(a)+h(b) − (a+b)·h(a/(a+b))，理由写的是「u(z)=(1−z)ln(1/(1−z)) 凸」，但 u''=−1/(1−z)<0（u 是凹的），**该不等式是假的**：a=b=0.01 时右端比 h(a+b) 大 1.46×10⁻⁴（≈ ab/ln2）。
- 另一会话写了 `review_stage7_corrected.py`，改用正确的损失项 h(a+b) ≥ h(a)+h(b) − z·h(a/z) − ab/((1−a−b)ln2)，(0,0) 角区仍全部认证通过（8 条不等式，盒子数基本不变，E≈6.5×10⁻⁶）。我本地重跑确认 PASS。
- 因此：**角区 (0,0) 的结论以修正后的版本为准**（另一会话已就地修改 `arb_stage7_corners.py`，我重跑 8 条 + (43,43) 全部通过；`review_stage7_corrected.py` 为对照脚本）；此前我报告的「角区 PASS」依赖了这个错误引理，属于我的错误，只是结论在修正后仍成立。
- 另外 `review_stage2_exactrad.py`（对 F42 内部区使用精确半径而非 float 转换）重跑 PASS（116284 盒子）。
- 教训：Arb 脚本里手推的初等不等式必须逐条审；其余引理（h(cx)≥c·h(x)、v≤h(v)/log₂(1/v₁) 等）我复核为真，但仍建议人工审阅 stage 6/7 全部放缩。

- 手推不等式与方法性假设的完整清单见 `AUDIT_LEMMAS.md`；压力测试脚本 `audit_lemmas.py`、`audit_structural.py`（共约 38 万点，0 反例）。

---

## 状态更新（2026-12-03）：F42Nonneg 在 Lean 内完全形式化（只剩服务器上跑内核检查）

目标：去掉 `thm48_of_arb` 的第一条假设 `F42Nonneg`，只用内核（`decide +kernel`，**不用** `native_decide`），公理只剩 propext / Classical.choice / Quot.sound。

**结构**
| 文件 | 内容 | 状态 |
|---|---|---|
| `F42Comp.lean`（无 Mathlib） | 2^-80 定点区间算术、atanh 级数对数界 `lnw`/`logPt`、`FsI`（函数包络）、`gradI`（两个方向导数包络）、单盒检查 `boxOk`、递归细分 `chk`；`lnw13`（ln2 常数）；`chk_of_children` | ✅ |
| `F42Sound.lean` | `Mem`、`mem_add/sub/neg/mul`（含取整方向）、`lnLoop_spec`、`lnw_spec`（级数下界用 `sum_le_hasSum`，上界用 `HbBound.log_ratio_le` 尾项） | ✅ 0 sorry |
| `F42Sound2.lean` | `logPt_spec`（m = w·2^e，2^e ≤ m 用 `Nat.log2_self_le`）、`lns_spec`、η/η' 包络、常数 λ、θ 包络、`FsI_sound`、`gradI_sound`、`hasDerivAt_Fs`（链式法则，`Real.hasDerivAt_binEntropy`）、`Fs_eq_F42`（= `LF42`） | ✅ 0 sorry |
| `F42Sound3.lean` | `boxOk_sound`（坐标 (x, d=y−x)；两次一维中值定理 `Convex.norm_image_sub_le_of_norm_hasDerivWithin_le`）、`chk_sound`（对 fuel 归纳，子盒覆盖父盒用 `Int.mul_ediv_mul_of_pos`）、`Pbox_lift`/`Pbox_of_level5`、`F42_interior`、`F42Nonneg_of_Pbox`（对称 + `F42_bdry` 边界区） | ✅ 0 sorry |
| `F42Run_000..076.lean`（生成） | 5673 条 `decide +kernel` 定理，每条 ≤150 次盒求值 | ⏳ 服务器 |
| `F42Tree.lean`（生成） | 1865 次 `chk_of_children` 把拆开的 34 棵重子树拼回 `chk 5 i j 26` | 依赖上面 |
| `F42Final.lean`（生成） | 把 1024 棵 level-5 子树串起来 → `F42Nonneg_proof : F42Nonneg`，以及 **`thm48_of_pointwise : PointwiseCerts → Thm48Claim`** | 依赖上面 |

区域：a = 3·2⁻¹⁵ < 10⁻⁴，b = 1−a，盒子是 [a,b] 内 (x,d) 的二进细分；判据 |∂ₓ+∂_y|·hx + |∂_y|·hd < Fs(中心)。Python 原型 `f42_int_proto.py` 与 Lean 逐位一致（190557 次盒求值全部通过）；`gen_f42_tasks.py` 生成全部 run/tree/final 文件（盒求值计数只用于负载均衡，正确性不依赖它）。

**本地已验证**：三份 soundness 文件 `#print axioms` = [propext, Classical.choice, Quot.sound]；把全部内核检查换成 `sorry` 的干跑（`F42_DRY=1 python gen_f42_tasks.py`）下 `F42Final` 整体编译通过（组装逻辑正确）；真实的 `F42Run_010`（2447 次求值）内核检查通过，189 s，峰值内存 3.2 GB。

**踩过的坑**
- 内核对 `Nat.mul x 2^80` 会按第二个参数展开 → 生成方程引理时 deep recursion。已改为字面量放在第一个因子（`Nat.mul oneN x`），数值不变。
- `norm_num` 证 `(0:ℝ) < 2^80` 会触发 maxRecDepth；`O` 改写成十进制字面量。
- 单个内核定理太大会吃光内存（旧版 `F42Run_05` 单棵子树 >12 GB，22 个并行进程把电脑弄崩溃）→ 现在每条定理 ≤150 次求值，每个进程峰值约 3.5 GB。

**服务器上运行**：把 `f42_lean_project.tgz`（不含 `.lake`）解压，`cd lean && JOBS=8 ./run_f42_server.sh`。脚本：取 Mathlib 缓存 → 编译 soundness → 按 JOBS 一批批跑 77 个 run 文件（约 4 CPU 小时，每文件约 3 分钟，内存按 4 GB/作业估）→ 组装 → 公理审计（出现 sorryAx 或公理不对就报 FAILED）。日志 `f42_server_build.log`，中断后重跑会跳过已完成模块。

跑通后：`F42Nonneg` 不再是假设；Theorem 48 只剩 `PointwiseCerts`（仍由 Arb 验证）。

## 状态更新（2026-12-03）：PointwiseCerts Lean 化 —— 第一阶段完成

**1. 矩阵半正定部分：已在 Lean 内完全证明（纯内核，无 native_decide）**

| 文件 | 内容 | 状态 |
|---|---|---|
| `PcData.lean`（生成，`pc_proto/gen_pc_data.py`） | 4 份证书的 P、S（45×45）、φ、w、v，全部为 2⁻⁹⁶ 的整数倍，精确 Int 字面量 | ✅ |
| `PcPsdData.lean`（生成，`pc_proto/gen_pc_psd.py`） | 8 个矩阵的整数证书 `M·2⁹⁶ = L·D·Lᵀ + N`（L 单位下三角、D ≥ 0、N 对称且对角占优） | ✅ |
| `PcDefs.lean` | 网格 g、`cellOf`、t_lin/t_psd、帽函数基 `elin`/`epsd`、`vecF`/`matF`；`vecF_nonneg`；`psdKernel_of`（矩阵二次型半正定 ⇒ `PsdKernel`） | ✅ 0 sorry |
| `PcPsd.lean` | `dd_psd`（对角占优 ⇒ 半正定）、`psd_real`（LDLᵀ+N 分解 ⇒ 半正定）、`psd_of_cert`/`psd_of_all`（整数证书 ⇒ `PsdKernel (matF M)`） | ✅ 0 sorry |
| `PcPsdCheck.lean` | 8 × `decide +kernel`（每个矩阵约 25 s，全部 5 分钟，本地完成）→ `Lfl_P_psd … chi_S_psd : PsdKernel (matF _)` | ✅ 公理 = [propext, Classical.choice, Quot.sound] |

**2. 内部区域（格子 1..42）的逐点不等式：新算法 + 整数原型 + Lean 计算核**

- 关键结构：在每个格子对 (i,j) 上，每个 G 都是 z = (x, y, k_x, k_y, h(s), h(r)) 的**二次多项式** F(z)，系数为常数（k = t_lin，格子 32/33 上 k = h）。梯度、Hessian 由链式法则给出：G_u = Σ F_k z_k,u，G_uv = Σ F_kl z_k,u z_l,v + Σ F_k z_k,uv；h'' = −1/(ln2·t(1−t)) 是闭式。
- 判据（二阶 Taylor）：G(m) − |G_u(m)| r_u − |G_v(m)| r_v − ½(|H_uu| r_u² + 2|H_uv| r_u r_v + |H_vv| r_v²) ≥ 0，Hessian 在整个盒子上取包络。Lean 里只需要一维引理：x 方向二阶 Taylor、G_y 在 x 方向的中值定理、y 方向二阶 Taylor。
- 变量选 t_lin 而不是 h(x)：否则 1/(h(g_{i+1})−h(g_i)) ≈ 1000 导致展开后抵消，损失 13 位精度（已修正，现在包络宽度 ≤ 1e-18）。
- **整数原型 `pc_proto/int2_proto.py`**（2⁻⁸⁰ 定点，对数与 F42Comp 逐位相同）：全部 7224 个内部任务 **16,932 个盒子**，全部通过，87 CPU 秒（arb 一阶方法 4400 万盒，arb 二阶 24 万盒）。
- 交叉验证：F(z) 及梯度与 arb `G_value` 在 400 个随机点一致（差 ≤ 1e-18 量级）；Hessian 包络与 arb 二阶对偶数的真值比较 7410 次无一违反；负对照（G 减去采样最小值 ±1e-7）：−1e-7 通过、+1e-7 打满预算失败（3 个任务）。
- **`PcComp.lean`**（无 Mathlib，计算核）：`hJ`（h, h', h''）、`zjet`、`Fval`/`Fgrad`/`der1`/`der2`、`boxOk`、递归 `chk`。注意 θ = 4/25（`thP`），不是 F42 的 θ（曾因误用 `F42Comp.thI` 导致内核判 false）。
- **内核基准**：45 盒任务 `decide +kernel` 约 20 s（0.44 s/盒）。**警告**：621 盒放在一条定理里，11 分钟后内存涨到 15 GB 仍未完成（已手动终止）——内核缓存随定理内求值数超线性增长。生产时每条定理 ≤ 50 盒（用类似 `chk_of_children` 的拼接），本地一次只跑 1–2 个这种进程。估计全部内部区域约 **2 CPU 小时**，纯内核可行。

**下一步**：PcComp 的 soundness（区间引理沿用 F42Sound；新增 h/h'/h'' 包络、二次型链式法则、二阶 Taylor）；把 `G1fun`/`G2`（Numerics.lean）在格子对上化成 F(z)（对 (i,j) 一般地证明，不逐个 ring）；第 6/7 阶段的条带与角点（格子 0、43）；最后组装 `PointwiseCerts`。

## 状态更新（2026-12-03）：PcComp（内部区域二阶检查器）的 soundness 完成

`PcComp.lean` 重构为 `boxOk = if diag then boxD else boxO` → `boxTest`（有效性 + 两次 `zjet`）→ `finalOk`（最后的整数不等式），计算与之前相同（`#eval` 复核）。`validB` 新增检查：`h''` 分母 ln2·t(1−t) 的区间下端 > 0（否则 `invI` 不保证正确）。

| 文件 | 内容 |
|---|---|
| `PcSound1.lean` | 一般的 floor/ceil 除法、`mem_invPos`/`mem_invI`/`mem_divI`、`mem_ln2I`、θ=4/25 常数、`hJ_sound`（h、h'、h'' 的包络）、`hasDerivAt_hb`、`hasDerivAt_hb1`、`sum6_mem`、`get_map` |
| `PcSound2.lean` | 实二次型 `Fr`、`FDr`、`D1r`、`D2r`；`Fval/Fgrad/der1/der2_sound`；链式法则 `hasDerivAt_Fr`、`hasDerivAt_D1` |
| `PcSound3.lean` | 实变量 `zR`、`z1R`、`z2R`（`k` = h 或 (h−hg)·iw）；沿任意直线的导数 `line_z`、`line_z1`；`zjet_sound`、`validB_sound` |
| `PcSound4.lean` | 一维二阶 Taylor 下界 `taylor_lower`（两次 `exists_hasDerivAt_eq_slope`）、`mvt_abs`、二维组合 `taylor2d` |
| `PcSound5.lean` | `finalOk_sound`、`boxTest_sound`（中心/半径形式的单盒定理） |
| `PcSound6.lean` | 盒子几何（Nat 表达式 ↔ 实坐标）、`boxO_sound`、`boxD_sound` |
| `PcSound7.lean` | `chk_sound`（对 fuel 归纳，跳过三角形外的盒子）、`cellO_sound`（矩形格子对）、`cellD_sound`（对角三角形） |
| `PcDemo.lean` | 端到端：`chk_cs_2_24_25`（45 盒，`decide +kernel` 22 s）⇒ `demo_cs_2_24_25 : TMem T RT → … → 0 ≤ Gr RT x y`；公理 = [propext, Classical.choice, Quot.sound] |

全部 0 sorry。**注意 soundness 的前提 `TMem T RT`**：任务字面量（Python 生成的系数区间、`hg`/`iw`）必须包住真实的实系数 `RT`。这一步还没在 Lean 里做。

**下一步**
- 归约引理：在 Lean 里从 `PcData` 计算出每个格子对的系数（可计算的 Lin/Quad 区间算术，与 `int2_proto.coeffs` 相同），证明它们包住真实系数，并证明在格子对上 `G1fun`/`G2`（Numerics）= `Gr RT`。对 (i,j) 一般地证明，不逐个 `ring`。
- 生产运行：为 `PcComp.chk` 写类似 `chk_of_children` 的拼接引理，每条定理 ≤ 50 盒；生成器、服务器脚本。
- 格子 0、43 的条带与角点；最后组装 `PointwiseCerts`。

## 状态更新（2026-12-03）：归约引理完成 —— 内部任务不再有可信数据

任务（系数区间、`hg`/`iw`）现在**在 Lean 内核里从 `PcData` 计算**，不再使用 Python 生成的字面量；soundness 的前提 `TMem` 和 “`Gr RT` = Numerics 中的不等式” 都已在 Lean 中证明，对 (i, j) 一般地成立。

| 文件 | 内容 |
|---|---|
| `PcCoef.lean`（可计算） | 抽象运算 `Ops α` 上的仿射/二次型 `Lin`/`Quad`，`mkSide`、`coeffsG`（只写一次，与 `int2_proto.coeffs` 相同）；区间实例 `iops`；`gN`（网格分子/10^6）、`dI`（m/2^96 → 2^-80 区间）、`hgComp`（`hJ` 算出的 h(g_k)）、`mkTask hgComp nm which i j : Task` |
| `PcReduce1.lean` | 关系引理：每个运算保持包含关系（`LRel`/`QRel`，含负区间的 `mem_invI'`），`coeffsG_rel`；输入的包含：`KRel_KI`、`mem_gI`、`mem_dI`、`mem_hg`（`gridPos_ok`、`cellSgn_ok` 两个小的内核检查） |
| `PcReduce2.lean` | 实数求值 `Lin.ev`、`Fr_add/sub/scale/prod/of`；帽函数基在闭格子 `[g_i, g_{i+1}]` 上的化简（包括右端点 `cellOf` 跳到 i+1 的情形）：`elin_cell`、`epsd_cell`、`vecF_cell`、`matF_cell`；`psiC_cell`（g_19 = 83/250，与原型的“格子 ≥ 19”一致）；**`G_eq`**：`Fr (coeffsG rops KR …) (zR (RS i) (RS j) x y) = Ge nm which x y`（x ≤ y） |
| `PcReduce3.lean` | **`task_sound`**：`chk (mkTask hgComp nm which i j) 0 0 0 f = true` ⇒ 对格子对中所有 x ≤ y 有 `0 ≤ Ge nm which x y`（`Ge` 与 `CertLfl/Cs/Gt/Chi` 中的表达式逐字相同，`P = matF`、`φ = vecF` 等） |
| `PcDemo2.lean` | 端到端（cs, G2, 格子 24×25）：`chk_mk_cs_2_24_25` 由 `decide +kernel` 证明（与字面量版本同速，约 23 s）⇒ `demo2_cs_2_24_25`；公理 = [propext, Classical.choice, Quot.sound] |

交叉核对：11 个覆盖各分支的任务（特殊格子 32/33、对角、G1、四个证书、ψ 的 i/j ≥ 19 情形），Lean `mkTask` 与 Python `coeffs` **逐位相同**，所以 Python 原型算出的分块树可以直接用来生成 Lean 定理。

**下一步**
- 生产运行：为 `PcComp.chk` 写拼接引理（子盒定理 ⇒ 父盒），每条定理 ≤ 50 盒；生成器（用 Python 原型确定分块树）；服务器脚本。7224 个任务、约 16,932 盒。
- 用 `task_sound` 把 903 个格子对拼成 `1 ≤ cellOf` 区域上的结论（x ≤ y，对称性给出 x > y）。
- 格子 0、43 的条带与角点（第 6/7 阶段）；最后组装 `PointwiseCerts`。

## 状态更新（2026-12-03）：内部格子的拆分、生成器与服务器脚本

| 文件 | 内容 |
|---|---|
| `lean/UCFormal/PcSplit.lean`（手写，已编译） | `chk_of_children`（四个子盒通过 ⇒ 父盒通过）；任务编号 `t = ((nm·2+(w−1))·43+i)·43+j < 14792`，`chkT t`（i ≤ j 之外的编号不做计算直接为真）；`ofRange`/`ofSingle`/`join`；`chk_of_all`；`cell42`（`min (cellOf z) 42`）与 **`interior_of`**：903 个格子对都检查通过 ⇒ 在 `g_1 ≤ x ≤ y ≤ g_43` 上 `0 ≤ Ge nm w x y` |
| `pc_proto/gen_pc_tasks.py` | 用 Python 原型（系数与 `mkTask` 逐位相同）求每个任务的盒子树；轻任务按编号连续分组（`List.all`，每条 ≤ 50 盒），14 个重任务用 `chk_of_children` 拆分；输出 `PcRun_000..094.lean`（500 条 `decide +kernel`，每文件约 200 盒）、`PcTree.lean`（47 次拼接）、`PcFinal.lean`（359 段链 ⇒ **`interior_all`**）、`lean/pc_tasks.json`。`PC_DRY=1` 生成 sorry 桩 |
| `lean/run_pc_server.sh` | 与 F42 相同的流程：Mathlib 缓存 → `PcSplit` → 按 JOBS 分批跑 95 个 run 文件 → `PcFinal` → 公理审计 |
| `lean_server_project.tgz` | F42 和 PC 两套任务合在一起的服务器包（不含 `.lake`、scratch、日志） |

最终定理（服务器跑完后）：
`interior_all : nm < 4 → (w = 1 ∨ w = 2) → g 1 ≤ x → x ≤ y → y ≤ g 43 → 0 ≤ Ge nm w x y`

验证情况：
- 原型：7224 个任务全部通过，共 14,103 次盒子检查（不含三角形外的跳过）。
- sorry 桩版本的整条组装链本地构建通过；`interior_all` 的公理 = 标准 3 个 + sorryAx（只来自桩）。
- 真实内核检查本地抽测 4 个文件全部通过：分组定理、重任务的拆分叶子各至少一个；每文件约 2–4 分钟，约 0.55 s/盒，全部约 2.2 CPU 小时。
- 内存（Windows 实测）：只导入 Mathlib 就有约 3.1 GB 工作集、8.2 GB 提交内存；run 文件峰值约 7 GB 工作集，几乎与文件大小（200 或 400 盒）无关。本地 6 路并行时出现 “failed to read .olean”，原因是提交内存耗尽，2 路并行就正常。服务器脚本按 8 GB/作业 估算 JOBS。

**下一步**
- 服务器：`tar xzf lean_server_project.tgz && cd lean && ./run_f42_server.sh && ./run_pc_server.sh`。
- `interior_all` 只覆盖 `[g_1, g_43]²`（x ≤ y；x > y 用对称性）。格子 0 和 43 的条带与角点（第 6/7 阶段）尚未形式化；之后组装 `PointwiseCerts`（还需要 `w, v ≥ 0` 与 PSD，这两部分已有）。

## 状态更新（2026-12-03）：边界格子（第 6/7 阶段）与最终组装

| 文件 | 内容 |
|---|---|
| `PbComp`、`PbIndex`、`PbRun_000..034`、`PbTree`、`PbAll` | 边界计算核心与 696 个任务（4 个证书 × G1/G2 × 87）：格子 0 列 `R(0,j)`、格子 43 行 `R(i,43)`、角点 `D(43,43)`，以及 `(0,0)` 角（`taskB` 爆破松弛，或 `taskD 0`）。`bdry_tasks : ∀ u < 696, RB u` 由 `decide +kernel` 证明，本地已全部跑通 |
| `PbSound1..6` | soundness 链：原子包络 → 系数包络 → `G_eqB`（`Fr8 = Ge`）→ 切线、弦、角点松弛（`tan_ineq`、`hb_chord`、`relax00_ineq`）→ 树检查器 → `taskR_sound`、`taskD_sound`、`corner_sound` |
| `PbFinal.lean`（新增） | 任务表解码（`decR0`、`decR43`、`decD43`、`decB`）；`Ge_le`：在 0 ≤ x ≤ y ≤ 1 上分四种情形（角、x 在格子 0、内部、y 在格子 43）；`Ge_symm`（P、S 的对称性取自 `PsdKernel.1`，`Rth` 对称）⇒ `Ge_all`；`cw_nonneg`、`cv_nonneg`（`decide +kernel`）；**`pointwise_of_interior : InteriorOK → PointwiseCerts`** |
| `Thm48.lean`（新增） | `interiorOK`（来自 `interior_all`）⇒ `pointwiseCerts_proof : PointwiseCerts` ⇒ **`thm48 : Thm48Claim`**（经 `thm48_of_pointwise`），文件末尾 `#print axioms UCFormal.thm48` |
| `lean/run_thm48_server.sh`（新增） | 依次执行 F42 → 内部 → 边界 → `Thm48`，并做公理审计 |

本地验证情况：
- `PbFinal` 已作为模块构建（18395 jobs）。`#print axioms UCFormal.PCC.pointwise_of_interior` 的结果是 [propext, Classical.choice, Quot.sound]。
- 拼接部分（以 `interior_all` 和 `F42Nonneg` 为假设推出 `Thm48Claim`）本地类型检查通过。
- `Thm48.lean` 依赖 `PcRun_001..094` 和 `F42Run_001..076`，本地还没有编译（重计算，留给服务器）。

**下一步（服务器）**：`tar xzf lean_server_project.tgz && cd lean && ./run_thm48_server.sh`。最后一行出现 “DONE: UCFormal.thm48 is kernel-checked” 并且公理只有标准 3 个，就说明 Theorem 48 已完整机检。

## 状态更新（2026-12-04）：Theorem 48 完整内核检查通过

在实验室 Linux 服务器上，从提交 `9733211a`（运行时记为 `91b788f0`，改写作者信息后 tree 不变）的全新检出开始完整构建，用的脚本是 `lean/scripts/verify_thm48_independent.sh`。构建范围包括 DualC 52 个、F42Run 77 个、PcRun 95 个、PbRun 35 个文件，以及各自的组装模块和 `Thm48`。完整构建于 2026-12-04 01:20 结束，审计结果为 **PASS**：

- `UCFormal.thm48`、`thm48_of_arb`、`thm48_of_pointwise`、`FC.F42Nonneg_proof`、`PCC.interior_all`、`PCC.pointwise_of_interior` 都只依赖 `[propext, Classical.choice, Quot.sound]`。
- 公理审计没有引用 `UnionClosed`、`freq`、`Thm48Claim`，而是把命题从头写出来，再直接以 `UCFormal.thm48` 作为证明项。类型检查通过，公理同样只有上面三个。
- 构建前后 `Statements.lean`（sha256 `27b16a50…`）、`Thm48.lean`、`lean-toolchain`、`lake-manifest.json` 的哈希都没有变化，`git status` 为空。
- 全程约 2 小时 13 分。并行数：F42 10 路，Pc 6 路，Pb 8 路。F42 开 16 路时，可用内存曾降到 6 GB。

详细记录（审计文件、输出、哈希、时间线）在 `verification/lean-kernel-run-2026-12-04/`。

**仍需人工完成**：确认 `Statements.lean` 中的定义符合数学意图。
**可选的加强项**：用 `lean4lean` 或 `nanoda` 做外部内核重放。
**发布前**：统一修正过时的注释，例如 `Statements.lean` 中的 "NOT proved"。改完要重新跑一遍完整验证。
