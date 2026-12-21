import Lean

namespace OpenAIVec.Rows

/-- Rows carry positional column pairs, not a map keyed by the index label.
The values represent already converted JSON scalars. -/
abbrev Fields := List (String × Option String)
abbrev Frame := List (Nat × Fields)

/-- The encoder pairs the original names with the values in ordinal order. -/
def encode (fields : Fields) : Fields :=
  (fields.map Prod.fst).zip (fields.map Prod.snd)

theorem encode_preserves_columns (fields : Fields) : encode fields = fields := by
  induction fields with
  | nil => rfl
  | cons field rest ih => simp [encode] at ih ⊢; exact ih

/-- A live cursor owns a single immutable input. Distinct invocations must
receive distinct handles. The DuckDB adapter tests check that assumption. -/
abbrev Store := Nat → Option Frame

inductive Action where
  | bind (id : Nat) (frame : Frame)
  | release (id : Nat)

def Action.owner : Action → Nat
  | .bind i _ | .release i => i

def step (s : Store) : Action → Store
  | .bind i frame => fun j => if j = i ∧ s i = none then some frame else s j
  | .release i => fun j => if j = i then none else s j

def run (s : Store) (steps : List Action) : Store := steps.foldl step s

def read (s : Store) (i : Nat) : Option Frame :=
  (s i).map fun rows => rows.map fun row => (row.1, encode row.2)

theorem read_preserves_rows (s : Store) (i : Nat) : read s i = s i := by
  simp [read, encode_preserves_columns]

theorem release_preserves_others (s : Store) (i j : Nat) (ne : j ≠ i) :
    read (step s (.release i)) j = read s j := by
  simp [read_preserves_rows, step, ne]

theorem other_actions_preserve_input (s : Store) (i : Nat) (steps : List Action)
    (other : ∀ a ∈ steps, a.owner ≠ i) : run s steps i = s i := by
  induction steps generalizing s with
  | nil => rfl
  | cons a rest ih =>
    have ne := (other a (by simp)).symm
    have tail : ∀ b ∈ rest, b.owner ≠ i := fun b hb => other b (by simp [hb])
    change run (step s a) rest i = s i
    rw [ih _ tail]
    cases a <;> simp [Action.owner] at ne <;> simp [step, ne]

/-- An arbitrary interleaving of other cursors' binds and releases cannot
change this call's columns, label sequence or position, even for repeated labels. -/
theorem isolated_read (s : Store) (i : Nat) (frame : Frame) (steps : List Action)
    (fresh : s i = none) (other : ∀ a ∈ steps, a.owner ≠ i) :
    read (run (step s (.bind i frame)) steps) i = some frame := by
  rw [read_preserves_rows, other_actions_preserve_input _ _ _ other]
  simp [step, fresh]

theorem release_removes_input (s : Store) (i : Nat) :
    read (step s (.release i)) i = none := by
  simp [read_preserves_rows, step]

/-- Bind A, bind B, read and release A, then read B. Both calls use the
same SQL projection, and the field names are taken from the input data. -/
private def exampleCase (id : String) (a b : Frame) : Lean.Json :=
  let bound := run (fun _ => none) [.bind 0 a, .bind 1 b]
  let after := step bound (.release 0)
  Lean.Json.mkObj [
    ("id", Lean.toJson id),
    ("inputs", Lean.toJson [a, b]),
    ("expected", Lean.toJson [read bound 0, read after 1])]

def cases : Lean.Json := Lean.toJson [
  exampleCase "rows-overlap" [(7, [("value", some "A")])] [(8, [("value", some "B")])],
  exampleCase "rows-shadow"
    [(4, [("__openaivec_input", some "one"), ("other", some "two")])]
    [(4, [("__OPENAIVEC_INPUT", some "three"), ("other", none)])],
  exampleCase "rows-duplicate-index"
    [(5, [("x.y", some "x"), ("X.Y", none)]), (5, [("x.y", some "y"), ("X.Y", some "z")])]
    [(6, [("a\"b", none)]), (6, [("a\"b", some "quoted")])]]

end OpenAIVec.Rows
