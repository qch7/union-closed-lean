module

public import Mathlib

@[expose] public section

import UCFormal.DualC_1_25
import UCFormal.DualC_26_50
import UCFormal.DualC_51_75
import UCFormal.DualC_76_100
import UCFormal.DualC_101_125
import UCFormal.DualC_126_150
import UCFormal.DualC_151_175
import UCFormal.DualC_176_200
import UCFormal.DualC_201_225
import UCFormal.DualC_226_250
import UCFormal.DualC_251_275
import UCFormal.DualC_276_300
import UCFormal.DualC_301_325
import UCFormal.DualC_326_350
import UCFormal.DualC_351_375
import UCFormal.DualC_376_400
import UCFormal.DualC_401_425
import UCFormal.DualC_426_450
import UCFormal.DualC_451_475
import UCFormal.DualC_476_500
import UCFormal.DualC_501_525
import UCFormal.DualC_526_550
import UCFormal.DualC_551_575
import UCFormal.DualC_576_600
import UCFormal.DualC_601_625
import UCFormal.DualC_626_650
import UCFormal.DualC_651_675
import UCFormal.DualC_676_700
import UCFormal.DualC_701_725
import UCFormal.DualC_726_750
import UCFormal.DualC_751_775
import UCFormal.DualC_776_800
import UCFormal.DualC_801_825
import UCFormal.DualC_826_850
import UCFormal.DualC_851_875
import UCFormal.DualC_876_900
import UCFormal.DualC_901_925
import UCFormal.DualC_926_950
import UCFormal.DualC_951_975
import UCFormal.DualC_976_1000
import UCFormal.DualC_1001_1025
import UCFormal.DualC_1026_1050
import UCFormal.DualC_1051_1075
import UCFormal.DualC_1076_1100
import UCFormal.DualC_1101_1125
import UCFormal.DualC_1126_1150
import UCFormal.DualC_1151_1175
import UCFormal.DualC_1176_1200
import UCFormal.DualC_1201_1225
import UCFormal.DualC_1226_1250
import UCFormal.DualC_1251_1275
import UCFormal.DualC_1276_1299

namespace UCFormal

open QCert

theorem ok2_all : ∀ N : ℕ, 1 ≤ N → N ≤ 1299 → ∃ C : QCert, C.Ok2 N := by
  intro N h1 h2
  rcases Nat.lt_or_ge N 26 with h | h
  · exact chunk_1_25 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 51 with h | h
  · exact chunk_26_50 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 76 with h | h
  · exact chunk_51_75 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 101 with h | h
  · exact chunk_76_100 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 126 with h | h
  · exact chunk_101_125 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 151 with h | h
  · exact chunk_126_150 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 176 with h | h
  · exact chunk_151_175 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 201 with h | h
  · exact chunk_176_200 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 226 with h | h
  · exact chunk_201_225 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 251 with h | h
  · exact chunk_226_250 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 276 with h | h
  · exact chunk_251_275 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 301 with h | h
  · exact chunk_276_300 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 326 with h | h
  · exact chunk_301_325 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 351 with h | h
  · exact chunk_326_350 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 376 with h | h
  · exact chunk_351_375 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 401 with h | h
  · exact chunk_376_400 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 426 with h | h
  · exact chunk_401_425 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 451 with h | h
  · exact chunk_426_450 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 476 with h | h
  · exact chunk_451_475 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 501 with h | h
  · exact chunk_476_500 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 526 with h | h
  · exact chunk_501_525 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 551 with h | h
  · exact chunk_526_550 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 576 with h | h
  · exact chunk_551_575 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 601 with h | h
  · exact chunk_576_600 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 626 with h | h
  · exact chunk_601_625 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 651 with h | h
  · exact chunk_626_650 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 676 with h | h
  · exact chunk_651_675 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 701 with h | h
  · exact chunk_676_700 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 726 with h | h
  · exact chunk_701_725 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 751 with h | h
  · exact chunk_726_750 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 776 with h | h
  · exact chunk_751_775 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 801 with h | h
  · exact chunk_776_800 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 826 with h | h
  · exact chunk_801_825 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 851 with h | h
  · exact chunk_826_850 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 876 with h | h
  · exact chunk_851_875 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 901 with h | h
  · exact chunk_876_900 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 926 with h | h
  · exact chunk_901_925 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 951 with h | h
  · exact chunk_926_950 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 976 with h | h
  · exact chunk_951_975 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1001 with h | h
  · exact chunk_976_1000 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1026 with h | h
  · exact chunk_1001_1025 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1051 with h | h
  · exact chunk_1026_1050 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1076 with h | h
  · exact chunk_1051_1075 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1101 with h | h
  · exact chunk_1076_1100 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1126 with h | h
  · exact chunk_1101_1125 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1151 with h | h
  · exact chunk_1126_1150 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1176 with h | h
  · exact chunk_1151_1175 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1201 with h | h
  · exact chunk_1176_1200 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1226 with h | h
  · exact chunk_1201_1225 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1251 with h | h
  · exact chunk_1226_1250 N (by omega) (by omega)
  rcases Nat.lt_or_ge N 1276 with h | h
  · exact chunk_1251_1275 N (by omega) (by omega)
  exact chunk_1276_1299 N (by omega) (by omega)

end UCFormal
