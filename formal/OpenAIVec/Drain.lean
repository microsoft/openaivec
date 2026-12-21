import OpenAIVec.Execution

namespace OpenAIVec.Drain

/-- Active calls are a multiset of their unjoined task counts. A task can be
a producer or a consumer. An observed exception or a request to cancel does
not count as a join. Entries are distinct published keys, oldest first. -/
structure Pool where
  calls : List Nat
  keys : List Nat

inductive Action where
  | start (tasks : Nat)
  | publish (key : Nat)
  | join (remaining : Nat)
  | leave

def step (limit : Nat) (s : Pool) : Action → Pool
  | .start n => { s with calls := n :: s.calls }
  | .publish k =>
    if s.calls.sum = 0 then s else { s with keys := s.keys.erase k ++ [k] }
  | .join n =>
    if n+1 ∈ s.calls then { s with calls := n :: s.calls.erase (n+1) } else s
  | .leave =>
    if 0 ∈ s.calls then
      let calls := s.calls.erase 0
      ⟨calls, Execution.pruneOldest limit calls.length s.keys⟩
    else s

def run (limit : Nat) (trace : List Action) : Pool :=
  trace.foldl (step limit) ⟨[], []⟩

private theorem sum_erase_zero (ns : List Nat) : (ns.erase 0).sum = ns.sum := by
  induction ns with
  | nil => rfl
  | cons n ns ih =>
    by_cases h : n = 0
    · simp [h]
    · simp [h, ih]

/-- No return, including an exceptional one, can discard unjoined tasks. -/
theorem leave_preserves_tasks (limit : Nat) (s : Pool) :
    (step limit s .leave).calls.sum = s.calls.sum := by
  simp only [step]
  split <;> simp [sum_erase_zero]

theorem active_preserves_keys (limit : Nat) (s : Pool)
    (active : (step limit s .leave).calls ≠ []) :
    (step limit s .leave).keys = s.keys := by
  simp only [step] at *
  split
  · rename_i h
    rw [ite_eq_left h] at active
    exact Execution.retention_preserves_active_results limit s.keys (Nat.ne_of_gt (List.length_pos_iff.mpr active))
  · rfl

private theorem stable (limit : Nat) (s : Pool) (a : Action)
    (bound : s.calls = [] → s.keys.length ≤ limit) :
    (step limit s a).calls = [] → (step limit s a).keys.length ≤ limit := by
  cases a with
  | start => simp [step]
  | publish =>
    by_cases h : s.calls = []
    · simp [step, h, bound h]
    · simp [step]; split <;> simp [h]
  | join =>
    simp only [step]
    split
    · simp
    · exact bound
  | leave =>
    simp only [step]
    split
    · intro h
      change s.calls.erase 0 = [] at h
      simp only [h, List.length_nil]
      exact Execution.retention_applies_at_quiescence _ _
    · exact bound

theorem quiescent_bound (limit : Nat) (trace : List Action) :
    (run limit trace).calls = [] →
    (run limit trace).calls.sum = 0 ∧ (run limit trace).keys.length ≤ limit := by
  intro empty
  refine ⟨by simp [empty], ?_⟩
  have aux (s : Pool) (steps : List Action) (b : s.calls = [] → s.keys.length ≤ limit) :
      (steps.foldl (step limit) s).calls = [] → (steps.foldl (step limit) s).keys.length ≤ limit := by
    induction steps generalizing s with
    | nil => exact b
    | cons a rest ih => exact ih _ (stable limit s a b)
  exact aux _ trace (by simp) empty

private def sample (id : String) (success : Bool) : Lean.Json :=
  -- Both invocations have one producer and two consumers. The second
  -- invocation publishes two results before the first one can return.
  let first : List Action := [.start 3, .start 3, .publish 1, .publish 2, .join 2, .join 1,
                .join 0, .leave]
  let last := first ++ (if success then [.publish 3] else []) ++ [.join 2, .join 1, .join 0, .leave]
  let snapshot := fun s : Pool => [s.calls.length, s.keys.length]
  Lean.Json.mkObj [("id", Lean.toJson id), ("during", Lean.toJson (snapshot (run 1 first))),
    ("after", Lean.toJson (snapshot (run 1 last))), ("retained", Lean.toJson (run 1 last).keys),
    ("workers", Lean.toJson (run 1 last).calls.sum)]

def cases : Lean.Json := Lean.toJson [
  sample "drain-success" true, sample "drain-error" false, sample "drain-cancel" false]

end OpenAIVec.Drain
