import Lean

namespace OpenAIVec.Admission

/-- Count logical slots across all callers of one wrapper. Each media slot
covers its sequential upload, requests and deletion. An SDK operation must
finish or be drained before the slot can be released. -/
inductive Kind where
  | text | media

inductive Outcome where
  | success | failure | cancelled

inductive Event where
  | acquire (kind : Kind)
  | retry (kind : Kind)
  | release (kind : Kind) (outcome : Outcome)

structure State where
  text : Nat := 0
  media : Nat := 0

def State.total (s : State) : Nat := s.text + s.media

def State.count (s : State) : Kind → Nat
  | .text => s.text
  | .media => s.media

/-- A full gate leaves the caller waiting. Retries use the caller's existing
slot. There is no assumption about the scheduling order of waiting callers. -/
def step (limit : Nat) (s : State) : Event → State
  | .acquire kind =>
    if s.total < limit then
      match kind with
      | .text => { s with text := s.text + 1 }
      | .media => { s with media := s.media + 1 }
    else s
  | .retry _ => s
  | .release .text _ => { s with text := s.text - 1 }
  | .release .media _ => { s with media := s.media - 1 }

def run (limit : Nat) (events : List Event) : State := events.foldl (step limit) {}

theorem step_bound (limit : Nat) (s : State) (e : Event) (bounded : s.total ≤ limit) :
    (step limit s e).total ≤ limit := by
  cases e with
  | acquire k =>
    cases k <;> simp only [step] <;> split <;> simp only [State.total] at * <;> omega
  | retry => exact bounded
  | release k _ => cases k <;> simp [step, State.total] at * <;> omega

theorem reachable_bound (limit : Nat) (events : List Event) : (run limit events).total ≤ limit := by
  have preserved (s : State) (bounded : s.total ≤ limit) :
      (events.foldl (step limit) s).total ≤ limit := by
    induction events generalizing s with
    | nil => exact bounded
    | cons e _ ih => exact ih _ (step_bound limit s e bounded)
  exact preserved {} (Nat.zero_le _)

theorem release_frees_slot (limit : Nat) (s : State) (kind : Kind) (outcome : Outcome)
    (active : 0 < s.count kind) : (step limit s (.release kind outcome)).total + 1 = s.total := by
  cases kind <;> simp [step, State.count, State.total] at * <;> omega

theorem free_slot_admits_request (limit : Nat) (s : State) (kind : Kind) (free : s.total < limit) :
    (step limit s (.acquire kind)).total = s.total + 1 := by
  cases kind <;> simp only [step, ite_eq_left free] <;> simp only [State.total] <;> omega

/-- Observe a saturated wave, quiescence, and fresh work after all slots
return. Queued requests may run between the first and second observation. -/
private def fixture (id : String) (limit : Nat) (calls : List (List String))
    (mode : String := "success") : Lean.Json :=
  let kinds := calls.flatten.map fun name => if name = "text" then Kind.text else Kind.media
  let initial := kinds.map Event.acquire
  let busy := run limit initial
  let outcome := if mode = "cancel" then Outcome.cancelled
                 else if mode = "failure" then Outcome.failure else Outcome.success
  let retries := if mode = "retry" then [Event.retry .text] else []
  let drained := initial ++ retries ++ List.replicate busy.text (.release .text outcome) ++
    List.replicate busy.media (.release .media outcome)
  let reused := drained ++ List.replicate limit (Event.acquire .media)
  let finished := reused ++ List.replicate limit (.release .media .success)
  let counts := [initial, drained, reused, finished].map fun events => (run limit events).total
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("limit", Lean.toJson limit), ("calls", Lean.toJson calls),
    ("mode", Lean.toJson mode), ("expected", Lean.toJson counts)]

def cases : Lean.Json :=
  let mixed := [["a.jpg", "b.jpg", "text"]]
  Lean.toJson [
    fixture "admit-mixed" 2 mixed,
    fixture "admit-overlap" 2 [["a.jpg", "b.jpg"], ["text"]],
    fixture "admit-files" 2 [["a.pdf", "b.pdf", "text"]],
    fixture "admit-retry" 2 mixed "retry",
    fixture "admit-cancel" 2 mixed "cancel",
    fixture "admit-failure" 2 mixed "failure",
    fixture "admit-serial" 1 mixed]

end OpenAIVec.Admission
