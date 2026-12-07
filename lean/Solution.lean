module

public import UCFormal.Thm48

public section

/-!
# Proved solution

This module imports the full proof development. `UCFormal.thm48 : UCFormal.Thm48Claim` is proved in
`UCFormal/Thm48.lean`. Comparator checks that this declaration, and the definitions it mentions
(`UCFormal.UnionClosed`, `UCFormal.freq`, `UCFormal.Thm48Claim`), are identical to those in
`Challenge.lean`, and that the proof uses only `propext`, `Classical.choice` and `Quot.sound`.
-/

#check @UCFormal.thm48
