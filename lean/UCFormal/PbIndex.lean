module

public import UCFormal.PbComp

@[expose] public section

/-!
# Boundary tasks: indexing and splitting (no analysis; used by the generated kernel checks)

Task index `k < 696`: `nm = k / 174`, `w = k / 87 % 2 + 1`, `u = k % 87`:
`u < 43` rectangle `(0, u+1)`, `43 ≤ u < 85` rectangle `(u−42, 43)`, `u = 85` triangle `(43,43)`,
`u = 86` the corner `(0,0)` (blow-up, or triangle).  `RB k`: some split tree makes task `k` pass.
-/

namespace UCFormal.PCC

def taskK (k : Nat) (T : Tr) : Bool :=
  if k % 87 < 43 then taskR (k / 174) (k / 87 % 2 + 1) 0 (k % 87 + 1) T
  else if k % 87 < 85 then taskR (k / 174) (k / 87 % 2 + 1) (k % 87 - 42) 43 T
  else if k % 87 = 85 then taskD (k / 174) (k / 87 % 2 + 1) 43 T
  else taskB (k / 174) (k / 87 % 2 + 1) T || taskD (k / 174) (k / 87 % 2 + 1) 0 T

def RB (k : Nat) : Prop := ∃ T, taskK k T = true

theorem ofR0 {nm w j k : Nat} {T : Tr} (h : taskR nm w 0 j T = true)
    (hk : k = nm * 174 + (w - 1) * 87 + (j - 1)) (hw : w = 1 ∨ w = 2) (hj : 1 ≤ j ∧ j ≤ 43) : RB k := by
  refine ⟨T, ?_⟩
  unfold taskK
  rw [if_pos (by omega), show k / 174 = nm by omega, show k / 87 % 2 + 1 = w by omega,
    show k % 87 + 1 = j by omega]
  exact h

theorem ofR43 {nm w i k : Nat} {T : Tr} (h : taskR nm w i 43 T = true)
    (hk : k = nm * 174 + (w - 1) * 87 + (i + 42)) (hw : w = 1 ∨ w = 2) (hi : 1 ≤ i ∧ i ≤ 42) : RB k := by
  refine ⟨T, ?_⟩
  unfold taskK
  rw [if_neg (by omega), if_pos (by omega), show k / 174 = nm by omega, show k / 87 % 2 + 1 = w by omega,
    show k % 87 - 42 = i by omega]
  exact h

theorem ofD43 {nm w k : Nat} {T : Tr} (h : taskD nm w 43 T = true)
    (hk : k = nm * 174 + (w - 1) * 87 + 85) (hw : w = 1 ∨ w = 2) : RB k := by
  refine ⟨T, ?_⟩
  unfold taskK
  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega), show k / 174 = nm by omega,
    show k / 87 % 2 + 1 = w by omega]
  exact h

theorem ofB {nm w k : Nat} {T : Tr} (h : taskB nm w T = true)
    (hk : k = nm * 174 + (w - 1) * 87 + 86) (hw : w = 1 ∨ w = 2) : RB k := by
  refine ⟨T, ?_⟩
  unfold taskK
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), show k / 174 = nm by omega,
    show k / 87 % 2 + 1 = w by omega, h]
  rfl

theorem ofD0 {nm w k : Nat} {T : Tr} (h : taskD nm w 0 T = true)
    (hk : k = nm * 174 + (w - 1) * 87 + 86) (hw : w = 1 ∨ w = 2) : RB k := by
  refine ⟨T, ?_⟩
  unfold taskK
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), show k / 174 = nm by omega,
    show k / 87 % 2 + 1 = w by omega, h, Bool.or_true]

theorem joinB {s n1 s2 n2 m : Nat} (h1 : ∀ u < n1, RB (s + u)) (h2 : ∀ u < n2, RB (s2 + u))
    (hs : s + n1 = s2) (hm : n1 + n2 = m) : ∀ u < m, RB (s + u) := by
  intro u hu
  by_cases h : u < n1
  · exact h1 u h
  · have := h2 (u - n1) (by omega)
    rw [show s2 + (u - n1) = s + u by omega] at this
    exact this

theorem oneB {k : Nat} (h : RB k) : ∀ u < 1, RB (k + u) := by
  intro u hu
  obtain rfl : u = 0 := by omega
  exact h

/-! ## splitting a tree into several kernel checks -/

theorem chkR_sx {C : Coef} {w i j : Nat} {rel : Bool} {a b : Tr} {X Y : Seg}
    (h1 : chkR C w i j rel a (lhalf X) Y = true) (h2 : chkR C w i j rel b (rhalf X) Y = true) :
    chkR C w i j rel (.sx a b) X Y = true := by simp [chkR, h1, h2]

theorem chkR_sy {C : Coef} {w i j : Nat} {rel : Bool} {a b : Tr} {X Y : Seg}
    (h1 : chkR C w i j rel a X (lhalf Y) = true) (h2 : chkR C w i j rel b X (rhalf Y) = true) :
    chkR C w i j rel (.sy a b) X Y = true := by simp [chkR, h1, h2]

theorem chkD_sx {C : Coef} {w i : Nat} {rel : Bool} {cap : QN} {a b : Tr} {X Y : Seg}
    (h1 : chkD C w i rel cap a (lhalf X) Y = true) (h2 : chkD C w i rel cap b (rhalf X) Y = true) :
    chkD C w i rel cap (.sx a b) X Y = true := by simp [chkD, h1, h2]

theorem chkD_sy {C : Coef} {w i : Nat} {rel : Bool} {cap : QN} {a b : Tr} {X Y : Seg}
    (h1 : chkD C w i rel cap a X (lhalf Y) = true) (h2 : chkD C w i rel cap b X (rhalf Y) = true) :
    chkD C w i rel cap (.sy a b) X Y = true := by simp [chkD, h1, h2]

theorem chkB_sx {C : Coef} {w : Nat} {a b : Tr} {X Y : Seg}
    (h1 : chkB C w a (lhalf X) Y = true) (h2 : chkB C w b (rhalf X) Y = true) :
    chkB C w (.sx a b) X Y = true := by
  show (chkB C w a (lhalf X) Y && chkB C w b (rhalf X) Y) = true
  rw [h1, h2]; rfl

theorem chkB_sy {C : Coef} {w : Nat} {a b : Tr} {X Y : Seg}
    (h1 : chkB C w a X (lhalf Y) = true) (h2 : chkB C w b X (rhalf Y) = true) :
    chkB C w (.sy a b) X Y = true := by
  show (chkB C w a X (lhalf Y) && chkB C w b X (rhalf Y)) = true
  rw [h1, h2]; rfl

/-- the preconditions of the blow-up task, separated from the tree -/
def preB (nm which : Nat) : Bool :=
  let C := coefB nm which 0 0
  let k := relK which
  decide (0 ≤ C.c.1) && decide (0 ≤ (get C.a 2).1) && decide (0 ≤ (get C.a 3).1) && linOk C k && absOk C (9 - k)

theorem taskB_of {nm w : Nat} {T : Tr} (hp : preB nm w = true)
    (h : chkB (coefB nm w 0 0) w T (0, 1, 1) (0, 1, 1) = true) : taskB nm w T = true := by
  unfold taskB; unfold preB at hp; simp only [Bool.and_eq_true] at hp ⊢
  exact ⟨hp, h⟩

end UCFormal.PCC
