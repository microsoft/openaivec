import OpenAIVec.Execution

namespace OpenAIVec.Adaptive

/-- A one-sample window with default thresholds, step ratios and no step cap.
Use integer seconds and cross multiplication to avoid rounding the estimate.
The adaptive target is distinct from the size of a short final chunk. -/
def measured (target minimum count returned ticks : Nat) : Nat :=
  if count ≠ returned ∨ count = 0 then target
  else if ticks * target < 30 * count ∧ target ≤ count then target + max 1 (target / 10)
  else if 60 * count < ticks * target then max minimum (target - max 1 (target / 5))
  else target

theorem mismatch_excluded (target minimum count returned ticks : Nat) (bad : count ≠ returned) :
    measured target minimum count returned ticks = target := by
  simp [measured, bad]

theorem measurement_floor (target minimum count returned ticks : Nat) (valid : minimum ≤ target) :
    minimum ≤ measured target minimum count returned ticks := by
  unfold measured
  split
  · omega
  split
  · omega
  split <;> omega

theorem short_batch_cannot_grow (target minimum count returned ticks : Nat)
    (valid : minimum ≤ target) (short : count < target) :
    measured target minimum count returned ticks ≤ target := by
  unfold measured
  split
  · omega
  split
  · omega
  split <;> omega

/-- A recognized size failure can reduce the target for later chunks.
The configured minimum does not restrict splits of the rejected chunk. -/
def reduced (target minimum failed : Nat) : Nat :=
  min target (max minimum (failed / 2))

theorem reduction_bounds (target minimum failed : Nat)
    (_positive : 0 < minimum) (valid : minimum ≤ target) :
    minimum ≤ reduced target minimum failed ∧ reduced target minimum failed ≤ target := by
  unfold reduced
  omega

theorem positive_chunk (target minimum remaining : Nat)
    (positive : 0 < minimum) (valid : minimum ≤ target) (pending : 0 < remaining) :
    0 < Execution.chunkSize none target remaining ∧ Execution.chunkSize none target remaining ≤ remaining := by
  simp only [Execution.chunkSize]
  omega

/-- Preorder of calls, including failed parents. The second list records the
terminal chunks in input order. Their success depends on the provider limit. -/
def splitTrace (provider : Nat) : Nat → Nat → List Nat × List Nat
  | 0, count => ([count], [count])
  | depth + 1, count =>
    if Execution.maySplit (decide (provider < count)) count (16 - (depth + 1)) then
      let left := splitTrace provider depth (count / 2)
      let right := splitTrace provider depth (count - count / 2)
      (count :: (left.1 ++ right.1), left.2 ++ right.2)
    else ([count], [count])

theorem split_preserves_count (provider depth count : Nat) :
    (splitTrace provider depth count).2.sum = count := by
  induction depth generalizing count with
  | zero => simp [splitTrace]
  | succ depth ih =>
    rw [splitTrace]
    split
    · simp [ih]; omega
    · simp

/-- Counting rejected parent calls as well, a nonempty chunk of n keys
causes at most 2n - 1 mapper calls in the split tree. -/
theorem split_call_bound (provider depth count : Nat) (positive : 0 < count) :
    (splitTrace provider depth count).1.length ≤ 2 * count - 1 := by
  induction depth generalizing count with
  | zero => simp [splitTrace]; omega
  | succ depth ih =>
    rw [splitTrace]
    split
    next allowed =>
      obtain ⟨left, right, _⟩ := Execution.split_children_nonempty allowed
      have a := ih _ left
      have b := ih _ right
      simp only [List.length_cons, List.length_append]
      omega
    · simp; omega

/-- A successful map consumes each distinct key once, in first-occurrence
order. Older untouched keys keep their relative order. Prune only at rest. -/
def retain (capacity : Nat) (older inputs : List Nat) : List Nat :=
  let touched := Execution.unseenKeys [] inputs
  Execution.pruneOldest capacity 0 (older.filter (· ∉ touched) ++ touched)

theorem first_touch_retention (a b : Nat) (distinct : a ≠ b) :
    retain 1 [] [a, b, a] = [b] := by
  simp [retain, Execution.unseenKeys, Execution.pruneOldest, Ne.symm distinct]

theorem retention_bound (capacity : Nat) (older inputs : List Nat) :
    (retain capacity older inputs).length ≤ capacity :=
  Execution.retention_applies_at_quiescence _ _

theorem positive_leaves (provider depth count : Nat) (positive : 0 < count) :
    ∀ n ∈ (splitTrace provider depth count).2, 0 < n := by
  induction depth generalizing count with
  | zero => simp [splitTrace, positive]
  | succ depth ih =>
    rw [splitTrace]
    split
    next allowed =>
      obtain ⟨left, right, _⟩ := Execution.split_children_nonempty allowed
      intro n member
      exact (List.mem_append.mp member).elim (ih _ left n) (ih _ right n)
    · simp [positive]

inductive Observation where
  | sample (count returned ticks : Nat)
  | sizeError (count : Nat)

def update (minimum target : Nat) : Observation → Nat
  | .sample count returned ticks => measured target minimum count returned ticks
  | .sizeError count => reduced target minimum count

theorem target_stays_positive (minimum target : Nat) (trace : List Observation)
    (positive : 0 < minimum) (valid : minimum ≤ target) :
    0 < trace.foldl (update minimum) target := by
  induction trace generalizing target with
  | nil => exact Nat.lt_of_lt_of_le positive valid
  | cons event rest ih =>
    apply ih
    cases event with
    | sample => exact measurement_floor _ _ _ _ _ valid
    | sizeError => exact (reduction_bounds _ _ _ positive valid).1

/-- A changed target begins a new measurement epoch. Splits are sequential,
so successful leaves before the last reduction belong to an earlier epoch. -/
def observeSplit (minimum provider : Nat) (state : Nat × List Nat) (count : Nat) : Nat × List Nat :=
  if count > provider then
    let next := reduced state.1 minimum count
    (next, if next < state.1 then [] else state.2)
  else (state.1, state.2 ++ [count])

/-- One initial chunk per fixture. Split cases keep a longer sample window
so that only size-error feedback changes the target during recovery. -/
private def fixture (id : String) (inputs : List Nat) (target : Nat)
    (minimum : Nat := 1) (ticks : Nat := 1) (returned : Option Nat := none)
    (provider : Nat := 100) (capacity : Nat := 100) (warm : List Nat := []) : Lean.Json :=
  let count := (Execution.unseenKeys warm inputs).length
  let actual := returned.getD count
  let trace := splitTrace provider 16 count
  let valid := actual == count
  let (nextSize, samples) := if provider < count then
      trace.1.foldl (observeSplit minimum provider) (target, [])
    else (measured target minimum count actual ticks, if valid then [count] else [])
  let expected := Lean.Json.mkObj [
    ("calls", Lean.toJson trace.1), ("target", Lean.toJson nextSize),
    ("samples", Lean.toJson samples),
    ("keys", Lean.toJson (if valid then retain capacity warm inputs else warm)),
    ("error", Lean.toJson (!valid))]
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("inputs", Lean.toJson inputs), ("warm", Lean.toJson warm),
    ("target", Lean.toJson target), ("minimum", Lean.toJson minimum), ("ticks", Lean.toJson ticks),
    ("returned", Lean.toJson returned), ("provider", Lean.toJson provider),
    ("window", Lean.toJson (if provider < count then 32 else 1)),
    ("capacity", Lean.toJson capacity), ("expected", expected)]

def cases : Lean.Json := Lean.toJson [
  fixture "adapt-short" [1, 2] 2 (returned := some 1),
  fixture "adapt-long" [1, 2] 2 (returned := some 3),
  fixture "adapt-full" (List.range 10) 10,
  fixture "adapt-tail" [1, 2] 10,
  fixture "adapt-slow" (List.range 10) 10 (ticks := 70),
  fixture "adapt-floor" (List.range 6) 6 (minimum := 4) (provider := 3),
  fixture "adapt-split" (List.range 9) 9 (provider := 2),
  fixture "adapt-lru" [1, 2, 1] 2 (capacity := 1),
  fixture "adapt-hit" [1, 2, 1] 2 (capacity := 1) (warm := [1])]

end OpenAIVec.Adaptive
