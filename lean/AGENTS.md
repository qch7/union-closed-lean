# AGENTS.md：给在本仓库工作的智能体 / 贡献者

本文件说明三件事：仓库的结构、怎么运行验证、什么情况下才算"Lean 成功证明了定理"。
仓库总览见根目录的 `../README.md`。

---

## 1. 要证明的是什么

主定理是 `UCFormal.thm48 : Thm48Claim`，在 `UCFormal/Thm48.lean`。陈述在 `UCFormal/Statements.lean`：

```lean
def UnionClosed (F : Finset (Finset (Fin n))) : Prop :=
  ∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F

noncomputable def freq (F : Finset (Finset (Fin n))) (i : Fin n) : ℝ :=
  ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card

def Thm48Claim : Prop :=
  ∀ (n : ℕ) (F : Finset (Finset (Fin n))), UnionClosed F → 2 ≤ F.card →
    ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ freq F i
```

意思是：`n` 元集上的并封闭集族只要至少含两个集合，就存在一个元素，至少有 0.38318 比例的集合包含它。

**信任基**：Lean 内核、Mathlib，以及上面这几行定义。其余一切都要经过内核检查。
`Statements.lean` 是唯一需要人读懂的部分；它的 docstring 里写着 "NOT proved; stated for review"，那是早期留下的旧注释，不代表现状。

## 2. 目录结构

```
lean/                     ← 本目录，Lean 4 工程（库名 UCFormal）
  lean-toolchain          leanprover/lean4:v4.36.0
  lakefile.toml           依赖 Mathlib v4.36.0（版本锁定在 lake-manifest.json）
  UCFormal.lean           默认构建目标（轻量部分，不含重计算）
  UCFormal/               全部源文件（约 357 个）
  scripts/                重计算的构建驱动（bash，面向 Linux 服务器）
  *_tasks.json            生成器写出的任务计划（只作记录，构建不读取）
../generators/            生成 *Run_*.lean 等文件的 Python 脚本（与 Lean 检查器逐位一致的镜像）
../verification/          Lean 之外的独立数值复核（Arb / python-flint、精确有理数）
../certificates/          证书数据 cp19_clean_certs_0383180.npz
../docs/                  证明蓝图、形式化日志、审计记录（中文）
../archive/               研究过程存档，不维护，不参与证明
```

### 证明的依赖链

```
Thm48Claim
 └─ thm48_of_pointwise (F42Final)        = thm48_of_arb F42Nonneg_proof
     ├─ thm48_of_arb : F42Nonneg → PointwiseCerts → Thm48Claim     （Assembly*, DualFinal, Tail* …）
     │    └─ DualCerts：N ≤ 1299 用 DualC_*/DualAll（反射证书），N ≥ 1300 用 Tail*（解析）
     ├─ F42Nonneg_proof                  F42Comp → F42Sound* → F42Run_000..076 → F42Tree → F42Final
     └─ PointwiseCerts                   Thm48.lean: pointwiseCerts_proof
          └─ pointwise_of_interior (PbFinal)
               ├─ PSD：PcPsd, PcPsdCheck（8 个矩阵）
               ├─ 边界格子：PbComp → PbSound1..6 → PbRun_000..034 → PbTree → PbAll
               └─ InteriorOK ← interior_all (PcFinal)
                    PcComp → PcSound* → PcReduce* → PcSplit → PcRun_000..094 → PcTree → PcFinal
```

`*Run_*.lean` 文件由生成器写出，每个文件含若干条 `theorem … := by decide +kernel`，每条的计算量控制在 ≤ 50 个盒子。
`*Sound*`、`*Reduce*`、`PbFinal` 等是手写的可靠性证明：只要 `chk … = true`，就推出对应的实数不等式。

## 3. 环境

- 安装 [elan](https://github.com/leanprover/elan)。工具链会按 `lean-toolchain` 自动安装。
- 在本目录执行 `lake exe cache get`，下载 Mathlib 的预编译 olean。不要从源码编译 Mathlib。
- 单个文件的类型检查：`lake env lean UCFormal/X.lean`（它导入的模块要先 build 好，仅导入 Mathlib 就要约 30 秒）。

### 内存与并行（重要）

- 只导入 Mathlib 就要约 3 GB 工作集、8 GB 提交内存。一个 `PcRun_*` 文件峰值约 7 GB，一个 `F42Run_*` 文件约 3.5 GB。
- **在桌面机上永远不要直接 `lake build` 一批 `*Run_*` 模块**：lake 会全部并行启动。曾经因为 22 个并行进程把 32 GB 的机器搞崩溃。
- 在 Windows 开发机上，同时最多跑 2 个 Lean 构建；更多会因提交内存耗尽报 "failed to read .olean"。
- 重计算一律用 `scripts/` 里的脚本，它们按 `JOBS` 分批构建。

## 4. 怎么跑验证

### 4.1 轻量部分（几分钟到几十分钟，可以在开发机上跑）

```sh
lake exe cache get
lake build                    # 默认目标 UCFormal：陈述、约化、DualCerts、Tail 等
lake build UCFormal.Check     # 公理审计：列出一批中间定理用到的公理
```

### 4.2 边界格子（约 2 CPU 小时，开发机上 JOBS=2 约 1 小时）

```sh
JOBS=2 scripts/run_pb_local.sh    # 35 个 PbRun 文件，分批构建，然后 PbAll
lake build UCFormal.PbFinal
```

### 4.3 完整定理（重计算，建议在 Linux 服务器上跑）

**推荐**：用 2026-12-04 完整验证时实际使用的脚本。它会新建工作目录、克隆固定提交、分批构建所有阶段，然后跑独立公理审计，把 `PASS` 或 `FAIL_<阶段>` 写到 `<工作目录>/evidence/STATUS`。验证记录见 `../verification/lean-kernel-run-2026-12-04/`。

```sh
tmux new -s thm48
F42_JOBS=10 PC_JOBS=6 PB_JOBS=8 bash scripts/verify_thm48_independent.sh ~/thm48_verify
```

在可用内存约 50 GB 的共享服务器上，F42 开 16 个并行进程时，可用内存曾降到 6 GB；改成 10 个后最低 17 GB。全程约 2 小时 15 分。服务器连不上 GitHub 时，可以设 `REPO_URL=<本地路径或 git bundle>`。

原有的分阶段脚本仍然可以用：

```sh
scripts/run_thm48_server.sh
```

在共享机器上要注意三点：

- 它们按**总内存**估算 `JOBS`，要手动设置；
- `run_f42_server.sh` 会让 Lake 同时启动 52 个 `DualC_*`，应先分批构建；
- 执行 `lake exe cache get` 之前要把 `ulimit -n` 调到 1024 以上，否则解压时会报 EMFILE。

依次执行：
1. `scripts/run_f42_server.sh`：F42Nonneg，77 个文件，约 4 CPU 小时；
2. `scripts/run_pc_server.sh`：内部格子，95 个文件，约 2.2 CPU 小时；
3. `scripts/run_pb_local.sh`：边界格子；
4. `lake build UCFormal.Thm48`，并检查公理。

脚本按内存自动选择 `JOBS`，也可以手动设 `JOBS=k`。每个阶段都可以重复运行，已完成的模块会跳过。日志写到本目录的 `*_build.log`（`f42_server_build.log`、`pc_server_build.log`、`pb_build.log`、`thm48_server_build.log`），已被 gitignore。

### 4.4 Lean 之外的复核（不属于 Lean 证明）

- `../verification/` 里是最初的 Arb 严格数值检查，以及 Lean 定义与脚本的交叉核对，需要 `pip install -r ../requirements.txt`。
  它们用来找证书和审计手推的不等式。它们输出 "PASS" **不能**当作证明（审计中确实发现过一个错误引理，见 `../docs/audit.md`）。
- 生成器可复现性：重跑 `../generators/` 里的轻量生成器后，`git status` 应当没有任何变化（命令见根 README）。
  `RInstN1299` 需要 `UC_ANALYTIC_FROM=1000`。`.gitattributes` 设为 `* -text`，文件按字节原样存储，不做换行转换。

## 5. 什么情况下算 Lean 成功证明了定理

**以下条件必须全部满足**：

1. **构建成功**：在干净的检出上（最好是新 clone），`lake build UCFormal.Thm48` 退出码为 0，没有任何 `error:`。
   `scripts/run_thm48_server.sh` 最后一行打印
   `DONE: UCFormal.thm48 is kernel-checked (axioms: propext, Classical.choice, Quot.sound)`。
2. **公理恰好是标准的 3 个**：构建输出（来自 `Thm48.lean` 末尾的 `#print axioms UCFormal.thm48`）必须**一字不差**是
   ```
   'UCFormal.thm48' depends on axioms: [propext, Classical.choice, Quot.sound]
   ```
   出现以下任何一项都**算失败**：
   - `sorryAx`：有 `sorry`，包括生成器 DRY 模式写出的桩；
   - `Lean.ofReduceBool` 或 `Lean.trustCompiler`：用了 `native_decide`，相当于信任编译器；
   - 任何其他名字：有人新增了 `axiom` 声明。
3. **陈述没有被改动**：
   - `UCFormal/Statements.lean` 的代码与参考版本一致：`git diff <参考提交> -- UCFormal/Statements.lean` 只能改注释。
     已审阅过的版本只差注释，sha256 分别是 `27b16a50df616de8ee2c3346253fe2038cb1e812a55636256891b1b880743f91`
     （首次公开提交）和 `80d7582341b9d445f4e5182b3bd87f55f8e3f9b672e0bb96d54a8f5fbd41cc7b`（2026-12-04 更新过时注释后）。
     验证脚本只接受这两个哈希（`STMT_SHAS`）。以后再改它的注释，要确认确实只改了注释，再把新哈希加进脚本。
   - `Thm48.lean` 里仍然是 `theorem thm48 : Thm48Claim`，类型没有被替换、弱化或加上额外假设。
4. **工具链和依赖没有被偷偷换掉**：`lean-toolchain` 与 `lake-manifest.json` 不变。如果有意升级，要把 1–3 重新做一遍。

**以下都不算"定理已证明"**：
- 只 build 了部分目标，例如 `UCFormal`、`PbFinal`、`Check`。它们证明的是带假设的中间结论：`thm48_of_arb` 需要 `F42Nonneg` 和 `PointwiseCerts`；`pointwise_of_interior` 需要 `InteriorOK`。
- 在 DRY 模式下（`F42_DRY=1`、`PC_DRY=1`、`PB_DRY=1`）生成的 `*Run_*.lean` 能编译。这只说明组装链能拼起来，公理里一定会有 `sorryAx`。
- `verification/` 里的 Arb 脚本全部通过。
- 文件里的注释或 docstring 写着 "proved"。注释可能过时，以 `#print axioms` 为准。
- 用旧 olean 回放出来的结果，而源文件已经改过。lake 会按内容哈希重建，一般不会出这种事；有疑问就新 clone 再跑一遍。

**当前状态**：2026-12-04 在提交 `9733211a` 的全新检出上完成了完整构建（运行时记为 `91b788f0`；之后改写历史只改了作者信息，两者的 tree 相同），以上 1–4 条全部满足，并用不引用仓库定义的独立重述做了公理审计。记录见 `../verification/lean-kernel-run-2026-12-04/README.md`。之后修改任何 `.lean` 文件，都要重新跑一遍完整验证。

**中间进度的审计点**（各自都应该只有 3 个标准公理）：

| 定理 | 模块 | 含义 |
|---|---|---|
| `UCFormal.thm48_of_arb` | `Check` | `F42Nonneg → PointwiseCerts → Thm48Claim` |
| `UCFormal.FC.F42Nonneg_proof` | `F42Final` | F42 ≥ 0（需要 F42Run 全部跑完） |
| `UCFormal.PCC.interior_all` | `PcFinal` | 内部格子（需要 PcRun 全部跑完） |
| `UCFormal.PCC.pointwise_of_interior` | `PbFinal` | `InteriorOK → PointwiseCerts`（需要 PbRun 全部跑完） |
| `UCFormal.thm48` | `Thm48` | 最终定理 |

## 6. 修改代码时的规则

- **不要改 `Statements.lean`**，除非人类明确批准，并且在提交说明里写清楚改了什么、为什么改。
- **不要**引入 `sorry`、`axiom`、`native_decide`、`implemented_by`、`@[extern]` 来"完成"证明。
- `*Run_*.lean`、`PcData.lean`、`PcPsdData.lean`、`DualC_*.lean`、`Inst.lean`、`RInst*.lean`、`TailNum.lean`、`TailG.lean`、`*Tree.lean`、`F42Final.lean`、`PcFinal.lean`、`PbAll.lean` 都是**生成文件**：改生成器再重新生成，不要手改。
  例外：`F42Final.lean` 末尾的 `thm48_of_pointwise` 是生成器写入的固定文本，要改也只能改生成器。
- 内核计算要拆小：一条 `decide +kernel` 定理 ≤ 50 个盒子。曾有一条 621 个盒子的定理 11 分钟吃到 15 GB 被杀掉。
- 提交和推送只在人类要求时进行。

### Module 系统（Palomar 要求）

- 每个 `.lean` 文件都必须是 module 形式：`module`、`public import …`、`@[expose] public section`（生成器和 `../generators/module_port/port_to_module.py` 会写出这个头）。新建文件要照做；`python scripts/check_lean_sources.py` 检查这条规则和 10,000 行上限。
- 在 module 文件里，Mathlib 里没有 `@[expose]` 的定义看不到函数体，`unfold`/`simp only [定义名]` 会失败；需要时加 `import all <定义所在的 Mathlib 模块>`（例子：`F42Bdry`、`HbBound`、`SingleEnt` 对 `Real.binEntropy`）。
- module 文件里的 `#eval` 找不到被导入定义的编译结果，调试用的 `#eval` 不要留在仓库里。
- `Challenge.lean` 里的三个定义必须与 `UCFormal/Statements.lean` 逐字一致（Comparator 比较它们）。

### 已知的坑

- `PbAll`、`PbTree`、`PbIndex` 的导入链里没有 Mathlib 战术，用不了 `norm_num`，要用 `decide`。
- 在 `first | … | …` 里嵌套 `(by norm_num)`，失败时只记录错误、不会回退到下一个分支。要用显式的情况分析。
- `unfold` 会留下 `have`/`let`，之后 `split_ifs` 会失败；改用 `simp only [定义名]`。
- 对 `(0:ℝ) < 2^80` 用 `norm_num` 会触发 maxRecDepth，改写成十进制字面量。
- 在内核求值的定义里，大字面量要放在 `Nat.mul` 的第一个因子。
- 假设名不要和已有函数重名（例如 `hi`、`hJ`），否则 elaboration 会出现奇怪的错误。
- 非线性目标 `nlinarith` 失败时，如果目标在乘积展开后是线性的，试 `linear_combination`。
