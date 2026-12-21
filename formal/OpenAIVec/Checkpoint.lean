import Lean
import OpenAIVec.Workflow

namespace OpenAIVec.Checkpoint

/-- Local atomic INSERT into an exclusively owned temporary table. The primary
key prevents duplicate work IDs. A committed NULL is distinct from no row. -/
abbrev Rows := List (Nat × Option String)

inductive Cut where
  | beforeInsert | afterInsert | beforeCount | afterRestore
deriving DecidableEq

def recover (rows batch : Rows) (cut : Cut) : Rows :=
  match cut with
  | .beforeInsert => rows
  | _ => rows ++ batch

structure Progress where
  completed : Nat
  succeeded : Nat
  unresolved : Nat

def progress (rows : Rows) : Progress :=
  let succeeded := (rows.filterMap Prod.snd).length
  ⟨rows.length, succeeded, rows.length - succeeded⟩

def remaining (work : List Nat) (rows : Rows) : List Nat :=
  Workflow.pending work (rows.map Prod.fst)

theorem committed_id_not_repeated (work : List Nat) (rows : Rows) (id : Nat) (value : Option String)
    (committed : (id, value) ∈ rows) : id ∉ remaining work rows := by
  intro repeated
  exact (Workflow.pending_excludes_committed _ _ _ |>.mp repeated).2
    (List.mem_map.mpr ⟨(id, value), committed, rfl⟩)

theorem recovered_progress (rows batch : Rows) (cut : Cut) :
    (progress (recover rows batch cut)).completed =
      rows.length + (if cut = .beforeInsert then 0 else batch.length) := by
  cases cut <;> simp [progress, recover]

theorem unresolved_counts_as_complete (rows : Rows) (id : Nat) :
    (progress ((id, none) :: rows)).unresolved = (progress rows).unresolved + 1 := by
  have := List.length_filterMap_le (f := Prod.snd) (l := rows)
  simp [progress]
  omega

/-- The work table covers the distinct non-null inputs. Only materialize
after all work IDs have a row, including IDs with null predictions. -/
def finish (work : List (Nat × String)) (rows source : Rows) : Option Rows :=
  if remaining (work.map Prod.fst) rows = [] then
    let lookup := fun text => (work.find? (fun w => w.2 == text)).bind fun w => (rows.lookup w.1).join
    some (Workflow.restore lookup source)
  else none

theorem publication_complete (work : List (Nat × String)) (rows source output : Rows)
    (done : finish work rows source = some output) :
    (∀ id ∈ work.map Prod.fst, id ∈ rows.map Prod.fst) ∧
      output.map Prod.fst = source.map Prod.fst := by
  unfold finish at done
  split at done
  next ready =>
    constructor
    · intro id member
      by_cases h : id ∈ rows.map Prod.fst
      · exact h
      · have pending : id ∈ remaining (work.map Prod.fst) rows :=
          (Workflow.pending_excludes_committed _ _ _).mpr ⟨member, h⟩
        simp [ready] at pending
    · cases done
      exact Workflow.restore_preserves_keys_and_order _ _
  · contradiction

theorem resumed_work_complete (work : List Nat) (rows : Rows) (result : Nat → Option String) :
    remaining work (rows ++ (remaining work rows).map fun id => (id, result id)) = [] := by
  apply Workflow.pending_after_completion_is_empty
  intro id member
  simp only [List.map_append, List.map_map, List.mem_append]
  by_cases h : id ∈ rows.map Prod.fst
  · exact Or.inl h
  · exact Or.inr (List.mem_map.mpr ⟨id, (Workflow.pending_excludes_committed _ _ _).mpr ⟨member, h⟩, rfl⟩)

private def counts (rows : Rows) : List Nat :=
  let p := progress rows
  [p.completed, p.succeeded, p.unresolved]

/-- Work IDs follow binary text order. Source rows are shown in row_id order,
including repeated inputs, SQL NULL input, and a committed NULL prediction. -/
private def fixture (id : String) (cut : Cut) (pilot : Bool := false) : Lean.Json :=
  let source : Rows := [(1, some "b"), (3, none), (6, some "a"), (8, some "b"), (11, some "z")]
  let work := [(1, "a"), (2, "b"), (3, "z")]
  let evaluate := fun (i : Nat) => (i, (work.lookup i).bind fun text =>
    if text = "b" then none else some ("done:" ++ text))
  let prior := if pilot then [] else [evaluate 1]
  let batch := if pilot then [evaluate 1] else if cut = .afterRestore then [evaluate 2, evaluate 3]
               else [evaluate 2]
  let recovered := recover prior batch cut
  let pending := remaining (work.map Prod.fst) recovered
  let final := recovered ++ pending.map evaluate
  let fault := match cut with
    | .beforeInsert => "before"
    | .afterInsert => "after"
    | .beforeCount => "count"
    | .afterRestore => "restore"
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("cut", Lean.toJson fault), ("pilot", Lean.toJson pilot),
    ("source", Lean.toJson source), ("progress", Lean.toJson (counts recovered)),
    ("remaining", Lean.toJson (pending.filterMap fun i => work.lookup i)),
    ("complete", Lean.toJson (counts final)), ("result", Lean.toJson (finish work final source))]

def cases : Lean.Json := Lean.toJson [
  fixture "cp-before" .beforeInsert,
  fixture "cp-after" .afterInsert,
  fixture "cp-count" .beforeCount,
  fixture "cp-pilot" .afterInsert true,
  fixture "cp-final" .afterRestore]

end OpenAIVec.Checkpoint
