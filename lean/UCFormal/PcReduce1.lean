module

public import UCFormal.PcSound7
public import UCFormal.PcCoef
public import UCFormal.PcDefs

@[expose] public section

/-!
# Reduction lemma, part 1: the interval coefficients enclose the exact real ones

`coeffsG` is evaluated twice: with intervals (`iops`, inputs from `PcData` and `hgComp`) and with reals
(`rops`, inputs `h(g_k)`, `g_k`, `m / 2^96`, exact constants).  Every operation preserves enclosure.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

noncomputable def rops : Ops ℝ := ⟨(· + ·), (· - ·), (· * ·), fun y => 1 / y, 0, 1⟩

/-! ## enclosure of the operations -/

lemma mem_invI' {Y : I} {y : ℝ} (hy : Mem Y y) (hs : 0 < Y.1 ∨ Y.2 < 0) : Mem (invI Y) (1 / y) := by
  rcases hs with h | h
  · exact mem_invI hy h
  · have h1 : ¬ (0 < Y.1) := by
      have := hy.1.trans hy.2
      have : Y.1 ≤ Y.2 := by exact_mod_cast this
      omega
    have hn := mem_neg hy
    have hp : 0 < (neg Y).1 := by simp only [neg]; omega
    have := mem_neg (mem_invPos hn hp)
    unfold invI; simp only [h1, ite_false]
    exact this.congr (by rw [one_div_neg_eq_neg_one_div, neg_neg])

def LRel (A : Lin I) (B : Lin ℝ) : Prop := Mem A.c B.c ∧ ∀ k, Mem (A.a k) (B.a k)
def QRel (A : Quad I) (B : Quad ℝ) : Prop :=
  Mem A.c B.c ∧ (∀ k, Mem (A.a k) (B.a k)) ∧ ∀ k l, Mem (A.q k l) (B.q k l)

lemma mem_iadd {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (iops.add X Y) (rops.add x y) :=
  mem_add hx hy
lemma mem_isub {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (iops.sub X Y) (rops.sub x y) :=
  mem_sub hx hy
lemma mem_imul {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (iops.mul X Y) (rops.mul x y) :=
  mem_mul hx hy
lemma mem_izero : Mem iops.zero rops.zero := mem_zero
lemma mem_ione : Mem iops.one rops.one := mem_oneI

lemma LRel_var (k : ℕ) : LRel (Lin.var iops k) (Lin.var rops k) := by
  refine ⟨mem_izero, fun j => ?_⟩
  simp only [Lin.var]; split_ifs
  · exact mem_ione
  · exact mem_izero
lemma LRel_cst {c : I} {c' : ℝ} (h : Mem c c') : LRel (Lin.cst iops c) (Lin.cst rops c') :=
  ⟨h, fun _ => mem_izero⟩
lemma LRel_add {A B : Lin I} {A' B' : Lin ℝ} (h1 : LRel A A') (h2 : LRel B B') :
    LRel (Lin.add iops A B) (Lin.add rops A' B') :=
  ⟨mem_iadd h1.1 h2.1, fun k => mem_iadd (h1.2 k) (h2.2 k)⟩
lemma LRel_sub {A B : Lin I} {A' B' : Lin ℝ} (h1 : LRel A A') (h2 : LRel B B') :
    LRel (Lin.sub iops A B) (Lin.sub rops A' B') :=
  ⟨mem_isub h1.1 h2.1, fun k => mem_isub (h1.2 k) (h2.2 k)⟩
lemma LRel_scale {s : I} {s' : ℝ} {A : Lin I} {A' : Lin ℝ} (hs : Mem s s') (h : LRel A A') :
    LRel (Lin.scale iops s A) (Lin.scale rops s' A') :=
  ⟨mem_imul hs h.1, fun k => mem_imul hs (h.2 k)⟩

lemma QRel_of {A : Lin I} {A' : Lin ℝ} (h : LRel A A') : QRel (Quad.of iops A) (Quad.of rops A') :=
  ⟨h.1, h.2, fun _ _ => mem_izero⟩
lemma QRel_add {A B : Quad I} {A' B' : Quad ℝ} (h1 : QRel A A') (h2 : QRel B B') :
    QRel (Quad.add iops A B) (Quad.add rops A' B') :=
  ⟨mem_iadd h1.1 h2.1, fun k => mem_iadd (h1.2.1 k) (h2.2.1 k), fun k l => mem_iadd (h1.2.2 k l) (h2.2.2 k l)⟩
lemma QRel_sub {A B : Quad I} {A' B' : Quad ℝ} (h1 : QRel A A') (h2 : QRel B B') :
    QRel (Quad.sub iops A B) (Quad.sub rops A' B') :=
  ⟨mem_isub h1.1 h2.1, fun k => mem_isub (h1.2.1 k) (h2.2.1 k), fun k l => mem_isub (h1.2.2 k l) (h2.2.2 k l)⟩
lemma QRel_scale {s : I} {s' : ℝ} {A : Quad I} {A' : Quad ℝ} (hs : Mem s s') (h : QRel A A') :
    QRel (Quad.scale iops s A) (Quad.scale rops s' A') :=
  ⟨mem_imul hs h.1, fun k => mem_imul hs (h.2.1 k), fun k l => mem_imul hs (h.2.2 k l)⟩
lemma QRel_prod {A B : Lin I} {A' B' : Lin ℝ} (h1 : LRel A A') (h2 : LRel B B') :
    QRel (Quad.prod iops A B) (Quad.prod rops A' B') := by
  refine ⟨mem_imul h1.1 h2.1, fun k => mem_iadd (mem_imul h1.1 (h2.2 k)) (mem_imul h2.1 (h1.2 k)),
    fun k l => ?_⟩
  simp only [Quad.prod]
  split_ifs
  · exact mem_imul (h1.2 k) (h2.2 k)
  · exact mem_iadd (mem_imul (h1.2 k) (h2.2 l)) (mem_imul (h1.2 l) (h2.2 k))
  · exact mem_izero

/-! ## sides and the whole construction -/

structure SRel (s : SideIn I) (s' : SideIn ℝ) : Prop where
  spec : s.spec = s'.spec
  a0 : Mem s.a0 s'.a0
  a1 : Mem s.a1 s'.a1
  phi0 : Mem s.phi0 s'.phi0
  phi1 : Mem s.phi1 s'.phi1
  w0 : Mem s.w0 s'.w0
  w1 : Mem s.w1 s'.w1
  v0 : Mem s.v0 s'.v0
  v1 : Mem s.v1 s'.v1
  sgn : 0 < (sub s.a1 s.a0).1 ∨ (sub s.a1 s.a0).2 < 0

structure SideRel (S : SideL I) (S' : SideL ℝ) : Prop where
  tl : LRel S.tl S'.tl
  om : LRel S.om S'.om
  h : LRel S.h S'.h
  phi : LRel S.phi S'.phi
  w : LRel S.w S'.w
  v : LRel S.v S'.v

lemma mkSide_rel {s : SideIn I} {s' : SideIn ℝ} (h : SRel s s') (vt vh : ℕ) :
    SideRel (mkSide iops s vt vh) (mkSide rops s' vt vh) := by
  have hW : Mem (iops.sub s.a1 s.a0) (rops.sub s'.a1 s'.a0) := mem_isub h.a1 h.a0
  have hiW : Mem (iops.inv (iops.sub s.a1 s.a0)) (rops.inv (rops.sub s'.a1 s'.a0)) := mem_invI' hW h.sgn
  have htl : LRel (if s.spec then Lin.scale iops (iops.inv (iops.sub s.a1 s.a0))
        (Lin.sub iops (Lin.var iops vt) (Lin.cst iops s.a0)) else Lin.var iops vh)
      (if s'.spec then Lin.scale rops (rops.inv (rops.sub s'.a1 s'.a0))
        (Lin.sub rops (Lin.var rops vt) (Lin.cst rops s'.a0)) else Lin.var rops vh) := by
    rw [h.spec]; split_ifs
    · exact LRel_scale hiW (LRel_sub (LRel_var vt) (LRel_cst h.a0))
    · exact LRel_var vh
  have hom := LRel_sub (LRel_cst mem_ione) htl
  have hh : LRel (if s.spec then Lin.var iops vh else Lin.add iops (Lin.cst iops s.a0) (Lin.scale iops
        (iops.sub s.a1 s.a0) (if s.spec then Lin.scale iops (iops.inv (iops.sub s.a1 s.a0))
        (Lin.sub iops (Lin.var iops vt) (Lin.cst iops s.a0)) else Lin.var iops vh)))
      (if s'.spec then Lin.var rops vh else Lin.add rops (Lin.cst rops s'.a0) (Lin.scale rops
        (rops.sub s'.a1 s'.a0) (if s'.spec then Lin.scale rops (rops.inv (rops.sub s'.a1 s'.a0))
        (Lin.sub rops (Lin.var rops vt) (Lin.cst rops s'.a0)) else Lin.var rops vh))) := by
    rw [h.spec]; split_ifs
    · exact LRel_var vh
    · exact LRel_add (LRel_cst h.a0) (LRel_scale hW (LRel_var vh))
  exact ⟨htl, hom, hh, LRel_add (LRel_scale h.phi0 hom) (LRel_scale h.phi1 htl),
    LRel_add (LRel_scale h.w0 hom) (LRel_scale h.w1 htl), LRel_add (LRel_scale h.v0 hom) (LRel_scale h.v1 htl)⟩

structure KRel (K : Cst I) (K' : Cst ℝ) : Prop where
  lam : Mem K.lam K'.lam
  oml : Mem K.oml K'.oml
  pl : Mem K.pl K'.pl
  t0 : Mem K.t0 K'.t0
  dl : Mem K.dl K'.dl
  Hc : Mem K.Hc K'.Hc
  Lf : Mem K.Lf K'.Lf
  cs : Mem K.cs K'.cs
  gt : Mem K.gt K'.gt
  chi : Mem K.chi K'.chi
  half : Mem K.half K'.half

structure PRel (D : PairIn I) (D' : PairIn ℝ) : Prop where
  sx : SRel D.sx D'.sx
  sy : SRel D.sy D'.sy
  P00 : Mem D.P00 D'.P00
  P01 : Mem D.P01 D'.P01
  P10 : Mem D.P10 D'.P10
  P11 : Mem D.P11 D'.P11
  S00 : Mem D.S00 D'.S00
  S01 : Mem D.S01 D'.S01
  S10 : Mem D.S10 D'.S10
  S11 : Mem D.S11 D'.S11

theorem coeffsG_rel {K : Cst I} {K' : Cst ℝ} (hK : KRel K K') {D : PairIn I} {D' : PairIn ℝ} (hD : PRel D D')
    (nm which i j : ℕ) : QRel (coeffsG iops K nm which i j D) (coeffsG rops K' nm which i j D') := by
  obtain ⟨t1, o1, h1, p1, w1, v1⟩ := mkSide_rel hD.sx 0 2
  obtain ⟨t2, o2, h2, p2, w2, v2⟩ := mkSide_rel hD.sy 1 3
  have hP := QRel_add (QRel_add (QRel_add (QRel_scale hD.P00 (QRel_prod o1 o2)) (QRel_scale hD.P01 (QRel_prod o1 t2)))
    (QRel_scale hD.P10 (QRel_prod t1 o2))) (QRel_scale hD.P11 (QRel_prod t1 t2))
  have hS := QRel_add (QRel_add (QRel_add (QRel_scale hD.S00 (QRel_prod o1 o2)) (QRel_scale hD.S01 (QRel_prod o1 t2)))
    (QRel_scale hD.S10 (QRel_prod t1 o2))) (QRel_scale hD.S11 (QRel_prod t1 t2))
  have hX := LRel_var 0
  have hY := LRel_var 1
  have hsum := LRel_scale hK.half (LRel_add h1 h2)
  have hQv := QRel_sub (QRel_sub (QRel_sub (QRel_sub
      (QRel_add (QRel_of (LRel_scale hK.lam (LRel_var 4)))
        (QRel_scale hK.oml (QRel_add (QRel_add hP (QRel_of p1)) (QRel_of p2))))
      (QRel_of hsum)) hS)
      (QRel_prod (LRel_sub (LRel_cst hK.pl) hX) w2)) (QRel_prod (LRel_sub (LRel_cst hK.pl) hY) w1)
  have hL := QRel_add hQv (QRel_of (LRel_scale hK.Lf hsum))
  have hch := mem_imul hK.cs hK.half
  unfold coeffsG
  dsimp only
  split_ifs
  · exact QRel_sub (QRel_sub (QRel_sub (QRel_of (LRel_var 5)) hP) (QRel_of p1)) (QRel_of p2)
  · exact hL
  · exact QRel_sub (QRel_sub hL (QRel_scale hch (QRel_prod (LRel_sub hX (LRel_cst hK.t0)) h1)))
      (QRel_scale hch (QRel_prod (LRel_sub hY (LRel_cst hK.t0)) h2))
  · exact QRel_sub hL (QRel_scale hch (QRel_prod (LRel_sub hY (LRel_cst hK.t0)) h2))
  · exact QRel_sub hL (QRel_scale hch (QRel_prod (LRel_sub hX (LRel_cst hK.t0)) h1))
  · exact hL
  · exact QRel_sub (QRel_sub (QRel_sub hQv (QRel_of (LRel_scale hK.gt hsum)))
      (QRel_prod (LRel_sub (LRel_cst hK.dl) h1) v2)) (QRel_prod (LRel_sub (LRel_cst hK.dl) h2) v1)
  · exact QRel_sub (QRel_sub (QRel_sub hL (QRel_of (LRel_scale hK.chi (LRel_sub hsum (LRel_cst hK.Hc)))))
      (QRel_prod (LRel_sub h1 (LRel_cst hK.Hc)) v2)) (QRel_prod (LRel_sub h2 (LRel_cst hK.Hc)) v1)

/-! ## the concrete inputs -/

noncomputable def KR : Cst ℝ := ⟨209 / 250, 1 - 209 / 250, 19159 / 50000, 83 / 250, 3 / 10, 21 / 25,
  33083 / 50000000, 94691 / 2000000, 152303 / 10000000, 36061 / 2000000, 1 / 2⟩

lemma mem_qI {n d : ℕ} (hd : 0 < d) {v : ℝ} (e : (n : ℝ) / d = v) : Mem (qI n d) v :=
  (mem_q hd).congr e

lemma KRel_KI : KRel KI KR := by
  constructor <;> (apply mem_qI (by norm_num); simp only [KR]; norm_num)

lemma gn_eq (k : ℕ) (hk : k ≤ 44) : g k = (gn k : ℝ) / ((1000000 : ℕ) : ℝ) := by
  interval_cases k <;> norm_num [g, gList, gn, gN]

lemma mem_gI {k : ℕ} (hk : k ≤ 44) : Mem (gI k) (g k) := mem_qI (by norm_num) (gn_eq k hk).symm

lemma mem_dI (m : ℤ) : Mem (dI m) (PC.val m) := by
  have h1 := ediv_le_div m 65536 (by norm_num)
  have h2 := cdiv_ge_div m 65536 (by norm_num)
  have e : PC.val m * O = (m : ℝ) / ((65536 : ℤ) : ℝ) := by unfold PC.val O; push_cast; field_simp; ring
  exact ⟨by rw [e]; exact h1, by rw [e]; exact h2⟩

/-- `posT` on the grid points `1 … 43` (needed for `hJ`) -/
def gridPos : Bool := (List.range 45).all fun k => k == 0 || 43 < k || posT (gI k)

theorem gridPos_ok : gridPos = true := by decide +kernel

lemma hgComp_get {k : ℕ} (h1 : 1 ≤ k) (h2 : k ≤ 43) : hgComp.getD k zero = (hJ (gI k)).1 := by
  have hk : k < 45 := by omega
  simp [hgComp, List.getD_eq_getElem?_getD, hk, h1, h2]

lemma mem_hg {k : ℕ} (h1 : 1 ≤ k) (h2 : k ≤ 43) : Mem (hgComp.getD k zero) (hb (g k)) := by
  rw [hgComp_get h1 h2]
  have hp : posT (gI k) = true := by
    have := List.all_eq_true.mp gridPos_ok k (List.mem_range.mpr (by omega))
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at this
    rcases this with (h | h) | h
    · omega
    · omega
    · exact h
  exact (hJ_sound hp (mem_gI (by omega))).1

/-- the real per-coordinate input on cell `i` -/
noncomputable def sideR (nm i : ℕ) : SideIn ℝ :=
  ⟨isSpec i, if isSpec i then g i else hb (g i), if isSpec i then g (i + 1) else hb (g (i + 1)),
    cof (cphi nm) i, cof (cphi nm) (i + 1), cof (cw nm) i, cof (cw nm) (i + 1), cof (cv nm) i, cof (cv nm) (i + 1)⟩

noncomputable def pairR (nm i j : ℕ) : PairIn ℝ :=
  ⟨sideR nm i, sideR nm j, ent (cP nm) i j, ent (cP nm) i (j + 1), ent (cP nm) (i + 1) j,
    ent (cP nm) (i + 1) (j + 1), ent (cS nm) i j, ent (cS nm) i (j + 1), ent (cS nm) (i + 1) j,
    ent (cS nm) (i + 1) (j + 1)⟩

/-- sign of the cell widths `a1 − a0` (all cells `1 … 42`) -/
def sideSgn (s : SideIn I) : Bool := decide (0 < (sub s.a1 s.a0).1) || decide ((sub s.a1 s.a0).2 < 0)
def cellSgn : Bool := (List.range 43).all fun i => i == 0 || sideSgn (sideI hgComp 0 i)

theorem cellSgn_ok : cellSgn = true := by decide +kernel

lemma SRel_side (nm : ℕ) {i : ℕ} (h1 : 1 ≤ i) (h2 : i ≤ 42) : SRel (sideI hgComp nm i) (sideR nm i) := by
  have hs : sideSgn (sideI hgComp 0 i) = true := by
    have := List.all_eq_true.mp cellSgn_ok i (List.mem_range.mpr (by omega))
    simp only [Bool.or_eq_true, beq_iff_eq] at this
    rcases this with h | h
    · omega
    · exact h
  simp only [sideSgn, Bool.or_eq_true, decide_eq_true_eq] at hs
  refine ⟨rfl, ?_, ?_, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, ?_⟩
  · simp only [sideI, sideR]; split_ifs
    · exact mem_gI (by omega)
    · exact mem_hg h1 (by omega)
  · simp only [sideI, sideR]; split_ifs
    · exact mem_gI (by omega)
    · exact mem_hg (by omega) (by omega)
  · simpa [sideI] using hs

lemma PRel_pair (nm : ℕ) {i j : ℕ} (hi : 1 ≤ i) (hi' : i ≤ 42) (hj : 1 ≤ j) (hj' : j ≤ 42) :
    PRel (pairI hgComp nm i j) (pairR nm i j) :=
  ⟨SRel_side nm hi hi', SRel_side nm hj hj', mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _,
    mem_dI _, mem_dI _⟩

end UCFormal.PCC
