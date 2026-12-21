import OpenAIVec.Execution

namespace OpenAIVec.Ownership

/-- One key during overlapping calls on a single proxy. Each acquisition issues
a fresh event token. A cached value is identified by its publishing generation.
Waits and notifications are histories, not counts of currently blocked callers. -/
structure Slot where
  next : Nat := 0
  owners : List Nat := []
  cached : Option Nat := none
  waiting : List Nat := []
  notified : List Nat := []

inductive Outcome where
  | success | failure | cancelled
deriving DecidableEq

inductive Action where
  | acquire
  | finish (token : Nat) (result : Outcome)

/-- Only the lock-protected changes are atomic. Mapping, retries and waiting
happen between them. Clearing and eviction are outside the active interval. -/
def step (s : Slot) : Action → Slot
  | .acquire =>
    if s.cached ≠ none then s
    else if s.owners = [] then { s with owners := [s.next], next := s.next + 1 }
    else { s with waiting := s.owners ++ s.waiting }
  | .finish token result =>
    if token ∈ s.owners then
      { s with
        owners := []
        notified := token :: s.notified
        cached := if result = .success then some token else none }
    else s

def run (trace : List Action) : Slot := trace.foldl step {}

/-- Every wait refers to a live event or a recorded notification. A live
owner is unique, has a fresh token, and cannot coexist with a cache hit. -/
structure Safe (s : Slot) : Prop where
  unique : s.owners.length ≤ 1
  live : ∀ t ∈ s.owners, t < s.next ∧ t ∉ s.notified ∧ s.cached = none
  issued : ∀ t ∈ s.notified, t < s.next
  waits : ∀ t ∈ s.waiting, t ∈ s.owners ∨ t ∈ s.notified

private theorem sole_owner (s : Slot) (safe : Safe s) (token : Nat) (h : token ∈ s.owners) :
    s.owners = [token] := by
  have short := safe.unique
  cases he : s.owners with
  | nil => simp [he] at h
  | cons first rest =>
    simp [he] at short
    subst rest
    simp [he] at h
    simp [h]

theorem step_safe (s : Slot) (safe : Safe s) (a : Action) : Safe (step s a) := by
  cases a with
  | acquire =>
    simp only [step]
    split
    · exact safe
    next miss =>
      have emptyCache : s.cached = none := by simpa using miss
      split
      next empty =>
        refine ⟨by simp, ?_, ?_, ?_⟩
        · have fresh : s.next ∉ s.notified := fun h => Nat.lt_irrefl _ (safe.issued _ h)
          simp [fresh, emptyCache]
        · exact fun t member => Nat.lt_succ_of_lt (safe.issued t member)
        · intro t member
          exact .inr ((safe.waits t member).resolve_left (by simp [empty]))
      · refine ⟨safe.unique, safe.live, safe.issued, ?_⟩
        intro t member
        exact (List.mem_append.mp member).elim Or.inl (safe.waits t)
  | finish token result =>
    simp only [step]
    split
    next current =>
      have single := sole_owner s safe token current
      refine ⟨by simp, by simp, ?_, ?_⟩
      · intro t member
        rcases List.mem_cons.mp member with rfl | old
        · exact (safe.live _ current).1
        · exact safe.issued t old
      · intro t member
        have registered := safe.waits t member
        simpa [single] using registered
    · exact safe

/-- This is a safety property for all finite traces. Actual progress requires
the owner to finish or cancel, notifications to be delivered, and fair scheduling. -/
theorem reachable_safe (trace : List Action) : Safe (run trace) := by
  suffices ∀ s, Safe s → Safe (trace.foldl step s) from
    this {} (by constructor <;> simp)
  induction trace with
  | nil => exact fun _ h => h
  | cons a rest ih => exact fun s h => ih (step s a) (step_safe s h a)

theorem busy_acquire_waits (s : Slot) (token : Nat) (safe : Safe s)
    (current : token ∈ s.owners) :
    (step s .acquire).owners = [token] ∧ (step s .acquire).waiting = token :: s.waiting := by
  simp [step, (safe.live token current).2.2, sole_owner s safe token current]

theorem publish_before_reuse (s : Slot) (token : Nat) (current : token ∈ s.owners) :
    token ∈ (step s (.finish token .success)).notified ∧
    (step (step s (.finish token .success)) .acquire).cached = some token ∧
    (step (step s (.finish token .success)) .acquire).owners = [] := by
  simp [step, current]

theorem rescue_after_failure (s : Slot) (token : Nat) (result : Outcome)
    (current : s.owners = [token]) (failed : result ≠ .success) :
    token ∈ (step s (.finish token result)).notified ∧
    (step (step s (.finish token result)) .acquire).owners = [s.next] := by
  simp [step, current, failed]

theorem stale_preserves_slot (s : Slot) (token : Nat) (result : Outcome)
    (stale : token ∉ s.owners) : step s (.finish token result) = s := by
  simp [step, stale]

/-- A recovery scan collects all available keys under the lock. A blocked
caller must finish any claims before it can wait on another key. -/
def claims (keys : List Nat) (slots : Nat → Slot) : List Nat :=
  keys.filter fun k => decide ((step (slots k) .acquire).next ≠ (slots k).next)

def recovery (keys : List Nat) (slots : Nat → Slot) : Execution.RecoveryDecision Nat :=
  Execution.recoveryDecision (claims keys slots) (keys.filter fun k => !(slots k).owners.isEmpty)

theorem wait_does_not_hold_claims (keys : List Nat) (slots : Nat → Slot) (key : Nat)
    (waiting : recovery keys slots = .wait key) :
    ∀ k ∈ keys, (step (slots k) .acquire).next = (slots k).next := by
  have empty : claims keys slots = [] := Execution.recovery_wait_without_owned waiting
  intro k member
  apply Classical.byContradiction
  intro changed
  have present : k ∈ claims keys slots := by simp [claims, member, changed]
  simp [empty] at present

/-- One owner holds every requested key. Block a second caller on its first
missing key, then release the owner. The two orders need not agree. The stale
fixture replays both finalizers from generation zero during the rescue. -/
private def fixture (label : String) (keys waiter : List Nat) (result : Outcome)
    (stale : Bool := false) : Lean.Json :=
  let requested := Execution.unseenKeys [] waiter
  let blocked := run [.acquire, .acquire]
  let released := step blocked (.finish 0 result)
  let rescued := step released .acquire
  let active := if stale then
      step (step rescued (.finish 0 .success)) (.finish 0 .failure)
    else rescued
  let done := step active (.finish 1 .success)
  let work := claims requested (fun _ => released)
  let waitKey := match recovery requested (fun _ => blocked) with
    | .wait key => some key
    | _ => none
  let mode := match result with
    | .success => "success"
    | .failure => "failure"
    | .cancelled => "cancel"
  let expected := Lean.Json.mkObj [
    ("waitKey", Lean.toJson waitKey),
    ("calls", Lean.toJson (if work.isEmpty then [keys] else [keys, work])),
    ("notified", Lean.toJson (released.notified.contains 0)),
    ("rescueLive", Lean.toJson (active.owners.contains 1 && !active.notified.contains 1 && active.cached.isNone)),
    ("values", Lean.toJson (waiter.map fun k => done.cached.map fun generation => [generation, k])),
    ("idle", Lean.toJson done.owners.isEmpty)]
  Lean.Json.mkObj [("id", Lean.toJson label), ("keys", Lean.toJson keys), ("waiter", Lean.toJson waiter),
    ("mode", Lean.toJson mode), ("stale", Lean.toJson stale), ("expected", expected)]

def cases : Lean.Json := Lean.toJson [
  fixture "owners-success" [1, 2] [1, 2, 1] .success,
  fixture "owners-failure" [1] [1, 1] .failure,
  fixture "owners-cancel" [1, 2] [2, 1] .cancelled,
  fixture "owners-opposite" [1, 2] [2, 1, 2] .failure,
  fixture "owners-stale" [1] [1] .cancelled true]

end OpenAIVec.Ownership
