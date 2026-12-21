import OpenAIVec.Execution

namespace OpenAIVec.RetryBudget

/-- One planned Responses request with SDK retries disabled. Time uses
monotonic integer ticks measured from the start of the first round. -/
structure Policy where
  maxAttempts : Nat
  maxValidationRetries : Nat
  deadline : Option Nat
  initialDelay : Nat := 1
  maxDelay : Nat := 3

inductive Reply where
  | success | invalid | retry | terminal | cancel

structure Event where
  reply : Reply
  duration : Nat
  retryAfter : Option Nat := none

inductive Result where
  | success | invalid | transport | terminal | cancel | timeout
deriving DecidableEq

structure Budget where
  remaining : Nat
  corrections : Nat
  ceiling : Nat
  elapsed : Nat := 0
  starts : List Nat := []
  waits : List Nat := []
  result : Option Result := none

def Budget.attempts (s : Budget) : Nat := s.starts.length

def initial (p : Policy) : Budget :=
  { remaining := p.maxAttempts
    corrections := p.maxValidationRetries
    ceiling := min p.initialDelay p.maxDelay }

inductive Decision where
  | stop (result : Result)
  | correct
  | wait (delay : Nat)

/-- The retryable event is HTTP 429. Fixtures choose the upper endpoint of
full jitter. A valid server wait takes precedence. A returned response with
invalid IDs enters validation only after the transport deadline check. -/
def decideReply (p : Policy) (s : Budget) (e : Event) : Decision :=
  match e.reply with
  | .terminal => .stop .terminal
  | .cancel => .stop .cancel
  | .retry =>
    match Execution.retryDecision (.status 429 false) (p.deadline.map (· - s.elapsed))
        s.remaining p.maxDelay s.ceiling e.retryAfter with
    | .wait delay => .wait delay
    | .deadline => .stop .timeout
    | .propagate => .stop .transport
  | .success => if p.deadline.any (· ≤ s.elapsed) then .stop .timeout else .stop .success
  | .invalid => if p.deadline.any (· ≤ s.elapsed) then .stop .timeout else .correct

/-- Only an available correction starts a fresh transport round. No decision
resets the elapsed clock, even when validation resets the delay ceiling. -/
def advance (p : Policy) (s : Budget) : Decision → Budget
  | .stop reason => { s with result := some reason }
  | .wait delay =>
    { s with
      elapsed := s.elapsed + delay
      waits := s.waits ++ [delay]
      ceiling := min p.maxDelay (s.ceiling * 2) }
  | .correct =>
    match s.corrections with
    | 0 => { s with result := some .invalid }
    | n + 1 =>
      { s with
        remaining := p.maxAttempts
        corrections := n
        ceiling := min p.initialDelay p.maxDelay }

def issue (s : Budget) (e : Event) : Budget :=
  { s with
    remaining := s.remaining - 1
    starts := s.starts ++ [s.elapsed]
    elapsed := s.elapsed + e.duration }

def step (p : Policy) (s : Budget) (e : Event) : Budget :=
  if s.result ≠ none then s
  else if p.deadline.any (· ≤ s.elapsed) then { s with result := some .timeout }
  else if s.remaining = 0 then { s with result := some .transport }
  else
    let sent := issue s e
    advance p sent (decideReply p sent e)

def run (p : Policy) (trace : List Event) : Budget := trace.foldl (step p) (initial p)

theorem terminal_stops (p : Policy) (s : Budget) (e : Event) (done : s.result ≠ none) :
    step p s e = s := by
  simp [step, done]

/-- Issued attempts plus unused round slots plus slots in unopened rounds. -/
def potential (p : Policy) (s : Budget) : Nat :=
  s.attempts + s.remaining + s.corrections * p.maxAttempts

private theorem advance_bound (p : Policy) (s : Budget) (d : Decision) :
    potential p (advance p s d) ≤ potential p s := by
  cases d with
  | stop | wait => exact Nat.le_refl _
  | correct =>
    cases h : s.corrections with
    | zero => simp [advance, h, potential, Budget.attempts]
    | succ n => simp [advance, h, potential, Budget.attempts, Nat.succ_mul]; omega

theorem step_bound (p : Policy) (s : Budget) (e : Event) :
    potential p (step p s e) ≤ potential p s := by
  simp only [step]
  split
  · exact Nat.le_refl _
  split
  · exact Nat.le_refl _
  split
  · exact Nat.le_refl _
  · apply Nat.le_trans (advance_bound _ _ _)
    simp [potential, issue, Budget.attempts]
    omega

/-- The transition system bounds every finite prefix, with no assumption
about the number of rounds, attempts or errors in the supplied trace. -/
theorem attempt_bound (p : Policy) (trace : List Event) :
    (run p trace).attempts ≤ p.maxAttempts * (p.maxValidationRetries + 1) := by
  have preserved (s : Budget) : potential p (trace.foldl (step p) s) ≤ potential p s := by
    induction trace generalizing s with
    | nil => exact Nat.le_refl _
    | cons e rest ih => exact Nat.le_trans (ih (step p s e)) (step_bound p s e)
  have h : potential p (run p trace) ≤ potential p (initial p) := preserved (initial p)
  have total : potential p (initial p) = p.maxAttempts * (p.maxValidationRetries + 1) := by
    simp [initial, potential, Budget.attempts, Nat.mul_succ, Nat.mul_comm, Nat.add_comm]
  rw [total] at h
  unfold potential at h
  omega

private theorem advance_starts (p : Policy) (s : Budget) (d : Decision) :
    (advance p s d).starts = s.starts := by
  cases d with
  | stop | wait => rfl
  | correct => cases h : s.corrections <;> simp [advance, h]

private theorem advance_elapsed (p : Policy) (s : Budget) (d : Decision) :
    (advance p s d).elapsed = s.elapsed + ((advance p s d).waits.sum - s.waits.sum) := by
  cases d with
  | stop | wait => simp [advance]
  | correct => cases h : s.corrections <;> simp [advance, h]

/-- The common clock charges the duration of each issued request and every
added sleep. In particular a validation correction cannot refund time. -/
theorem elapsed_accounting (p : Policy) (s : Budget) (e : Event) :
    (step p s e).elapsed =
      s.elapsed + (if s.attempts < (step p s e).attempts then e.duration else 0) +
        ((step p s e).waits.sum - s.waits.sum) := by
  simp only [step]
  split
  · simp
  split
  · simp [Budget.attempts]
  split
  · simp [Budget.attempts]
  · rw [advance_elapsed]
    simp [Budget.attempts, advance_starts, issue]

theorem starts_before_deadline (p : Policy) (trace : List Event) (deadline : Nat)
    (limited : p.deadline = some deadline) : ∀ t ∈ (run p trace).starts, t < deadline := by
  have valid (s : Budget) (e : Event) (h : ∀ t ∈ s.starts, t < deadline) :
      ∀ t ∈ (step p s e).starts, t < deadline := by
    simp only [step, limited, Option.any_some]
    split
    · exact h
    split
    · exact h
    next before =>
      split
      · exact h
      · rw [advance_starts]
        intro t member
        rcases List.mem_append.mp member with old | new
        · exact h t old
        · have same : t = s.elapsed := List.mem_singleton.mp new
          simpa [same] using before
  have preserved (s : Budget) (h : ∀ t ∈ s.starts, t < deadline) :
      ∀ t ∈ (trace.foldl (step p) s).starts, t < deadline := by
    induction trace generalizing s with
    | nil => exact h
    | cons e rest ih => exact ih _ (valid _ e h)
  exact preserved (initial p) (by simp [initial])

private def Reply.label : Reply → String
  | .success => "success"
  | .invalid => "invalid"
  | .retry => "retry"
  | .terminal => "terminal"
  | .cancel => "cancel"

private def Result.label : Result → String
  | .success => "success"
  | .invalid => "invalid"
  | .transport => "transport"
  | .terminal => "terminal"
  | .cancel => "cancel"
  | .timeout => "timeout"

private def fixture (id : String) (attempts corrections : Nat) (deadline : Option Nat)
    (events : List Event) : Lean.Json :=
  let p : Policy := ⟨attempts, corrections, deadline, 1, 3⟩
  let final := run p events
  let expected := Lean.Json.mkObj [
    ("starts", Lean.toJson final.starts), ("waits", Lean.toJson final.waits),
    ("timeouts", Lean.toJson (final.starts.map fun start => deadline.map (· - start))),
    ("result", Lean.toJson (final.result.map Result.label))]
  let trace := events.map fun event => Lean.Json.mkObj [
    ("reply", Lean.toJson event.reply.label), ("duration", Lean.toJson event.duration),
    ("retryAfter", Lean.toJson event.retryAfter)]
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("attempts", Lean.toJson attempts), ("corrections", Lean.toJson corrections),
    ("initialDelay", Lean.toJson p.initialDelay), ("maxDelay", Lean.toJson p.maxDelay),
    ("deadline", Lean.toJson deadline), ("events", Lean.toJson trace), ("expected", expected)]

/-- Trailing successes after terminal errors detect unwanted extra attempts. -/
def cases : Lean.Json :=
  let retry : Event := { reply := .retry, duration := 1 }
  let invalid : Event := { reply := .invalid, duration := 1 }
  let success : Event := { reply := .success, duration := 1 }
  Lean.toJson [
    fixture "retry-tight" 2 1 (some 12)
      [{ retry with retryAfter := some 2 }, invalid, { retry with retryAfter := some 3 }, success],
    fixture "retry-exhausted" 2 3 (some 12) [retry, retry, success],
    fixture "retry-invalid" 3 1 (some 12) [invalid, invalid, success],
    fixture "retry-terminal" 3 1 (some 12) [retry, { reply := .terminal, duration := 1 }, success],
    fixture "retry-cancel" 3 1 (some 12) [invalid, { reply := .cancel, duration := 1 }, success],
    fixture "retry-deadline" 3 1 (some 5)
      [{ invalid with duration := 3 }, { retry with retryAfter := some 1 }, success],
    fixture "retry-late" 3 1 (some 3) [invalid, { success with duration := 2 }],
    fixture "retry-cap" 3 1 (some 12) [{ retry with retryAfter := some 4 }, success],
    fixture "retry-no-deadline" 4 1 none [retry, retry, retry, invalid, retry, success]]

end OpenAIVec.RetryBudget
