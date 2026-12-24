import OpenAIVec.Execution
import OpenAIVec.Integrations

namespace OpenAIVec.NumericResults

namespace Cosine

abbrev Rows := List (List Int)

def RectangularPair (left right : Rows) : Prop :=
  left.length = right.length ∧ ∃ dim, ∀ row ∈ left ++ right, row.length = dim

def compatible (left right : Rows) : Bool :=
  let dim := (left.head?.map List.length).getD 0
  (left.length == right.length) && (left ++ right).all (fun row => row.length == dim)

theorem compatible_iff_rectangular (left right : Rows) :
    compatible left right = true ↔ RectangularPair left right := by
  simp only [compatible, RectangularPair, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  constructor
  · intro ⟨count, widths⟩
    exact ⟨count, _, widths⟩
  · rintro ⟨count, dim, widths⟩
    refine ⟨count, ?_⟩
    cases left with
    | nil =>
      have empty : right = [] := by simpa using count.symm
      simp [empty]
    | cons first rest =>
      have firstWidth := widths first (by simp)
      intro row member
      simpa [firstWidth] using widths row member

/-- Exact integer moments model the dot product and squared norms without
claiming a floating-point square root or division theorem. -/
def moments (left right : List Int) : Option (Int × Int × Int) :=
  let l := (left.map (fun x => x * x)).sum
  let r := (right.map (fun x => x * x)).sum
  if l = 0 ∨ r = 0 then none
  else some (((left.zip right).map fun (x, y) => x * y).sum, l, r)

theorem zero_vector_has_no_score (count : Nat) (row : List Int) :
    moments (List.replicate count 0) row = none ∧ moments row (List.replicate count 0) = none := by
  simp [moments, List.map_replicate]

def evaluate (left right : Rows) : Option (List (Option (Int × Int × Int))) :=
  if compatible left right then some ((left.zip right).map fun (l, r) => moments l r) else none

theorem evaluate_preserves_count (left right : Rows) (scores : List (Option (Int × Int × Int)))
    (accepted : evaluate left right = some scores) : scores.length = left.length := by
  by_cases check : compatible left right = true
  · have count := ((compatible_iff_rectangular left right).mp check).1
    simp [evaluate, check] at accepted
    rw [← accepted]
    simp [← count]
  · simp [evaluate, check] at accepted

private def fixture (id storage : String) (left right : Rows) : Lean.Json :=
  Lean.Json.mkObj [("id", Lean.toJson id), ("storage", Lean.toJson storage),
    ("left", Lean.toJson left), ("right", Lean.toJson right), ("expected", Lean.toJson (evaluate left right))]

def cases : Lean.Json := Lean.toJson [
  fixture "cosine-int8" "int8" [[100, 100], [100, 100]] [[100, 100], [100, -100]],
  fixture "cosine-broadcast" "int8" [[1]] [[1, 1]],
  fixture "cosine-ragged-offsets" "variable" [[1], [0, 0, 1]] [[1, 0], [0, 1]],
  fixture "cosine-fixed-zero" "fixed" [[1, 0], [1, 1], [0, 0]] [[-1, 0], [1, 0], [1, 0]],
  fixture "cosine-variable-order" "variable" [[0, 1], [1, 0]] [[1, 0], [1, 0]],
  fixture "cosine-empty" "variable" [] []]

end Cosine

namespace Spark

open OpenAIVec.Integrations

abbrev SignedLong (n : Int) : Prop := OpenAIVec.Integrations.Spark.SignedLong n

def longValue (path : String) : Option Int → Except String (Option Int)
  | none => .ok none
  | some n => if SignedLong n then .ok (some n) else .error path

theorem long_value_exact (path : String) (input output : Int) :
    longValue path (some input) = .ok (some output) ↔ SignedLong input ∧ output = input := by
  by_cases bounded : SignedLong input
  · rw [longValue, ite_eq_left bounded]
    constructor
    · intro ok
      exact ⟨bounded, (Option.some.inj (Except.ok.inj ok)).symm⟩
    · rintro ⟨_, rfl⟩
      rfl
  · rw [longValue, ite_eq_right bounded]
    simp [bounded]

theorem long_value_rejects_outside (path : String) (input : Int) :
    longValue path (some input) = .error path ↔ ¬SignedLong input := by
  by_cases bounded : SignedLong input
  · rw [longValue, ite_eq_left bounded]
    constructor
    · intro impossible
      cases impossible
    · intro unbounded
      exact False.elim (unbounded bounded)
  · rw [longValue, ite_eq_right bounded]
    exact ⟨fun _ => bounded, fun _ => rfl⟩

theorem missing_long_stays_null (path : String) : longValue path none = .ok none := rfl

theorem numeric_types_under_optional_and_array :
    sqlType .spark (.optional .pep604 (.scalar .integer)) = some (.atom "LongType") ∧
    sqlType .spark (.array (.optional .pep604 (.scalar .floating))) =
      some (.array (.atom "DoubleType")) := ⟨rfl, rfl⟩

/-- The double probes are exactly representable integers in binary64, not
necessarily in binary32. Nullability and integer range are modeled separately
from the real Spark and Arrow serialization tests. -/
structure Nested where
  id : Int
  ids : List (Option Int)
  amounts : List Int
  deriving Lean.ToJson

structure Row where
  id : Option Int
  amount : Int
  nested : Option Nested := none
  deriving Lean.ToJson

def validateRow : Option Row → Except String (Option Row)
  | none => .ok none
  | some row => do
    let _ ← longValue "id" row.id
    if let some nested := row.nested then
      let _ ← longValue "nested.id" (some nested.id)
      for (value, index) in nested.ids.zipIdx do
        let _ ← longValue s!"nested.ids[{index}]" value
    return some row

private def fixture (id : String) (inputs : List (Option Row)) : Lean.Json :=
  let expected := match inputs.mapM validateRow with
    | .ok rows => Lean.Json.mkObj [("rows", Lean.toJson rows)]
    | .error path => Lean.Json.mkObj [("rejected", Lean.toJson path)]
  Lean.Json.mkObj [("id", Lean.toJson id), ("inputs", Lean.toJson inputs), ("expected", expected)]

def cases : Lean.Json := Lean.toJson [
  fixture "spark-numeric-signed" [
    some { id := some (-(2 ^ 63)), amount := 16777217 },
    some { id := some (2 ^ 63 - 1), amount := -16777217 }],
  fixture "spark-numeric-nullable" [
    some ⟨some (2 ^ 53 + 1), 16777217, some ⟨-(2 ^ 63), [some (2 ^ 63 - 1), none], [16777217]⟩⟩,
    none, some { id := none, amount := 1 }],
  fixture "spark-numeric-root-outside" [some { id := some (2 ^ 63), amount := 0 }],
  fixture "spark-numeric-nested-outside" [some ⟨none, 0, some ⟨-(2 ^ 63) - 1, [], []⟩⟩],
  fixture "spark-numeric-array-outside" [some ⟨none, 0, some ⟨0, [none, some (2 ^ 63)], []⟩⟩]]

end Spark

namespace Embeddings

open OpenAIVec.Execution

abbrev Vector := List Int

/-- Cache keys stand for successful, retained provider values. One request
can hold every unseen key in these traces; failures and eviction are excluded. -/
structure Batch where
  cached : List String
  requests : List (List String)
  rows : List Vector

def read (provider : String → Vector) (cached keys : List String) : Batch :=
  let fresh := unseenKeys cached keys
  ⟨cached ++ fresh, if fresh.isEmpty then [] else [fresh], restoreOrder provider keys⟩

def edit (batch : Batch) (index : Nat) (replacement : Vector) : Batch :=
  { batch with rows := batch.rows.set index replacement }

theorem edit_preserves_other_result (batch : Batch) (selected other : Nat) (value : Vector)
    (different : selected ≠ other) :
    (edit batch selected value).rows[other]? = batch.rows[other]? := by
  simp [edit, List.getElem?_set_ne, different]

theorem read_after_edit_is_cache_hit (provider : String → Vector) (cached keys later : List String)
    (index : Nat) (replacement : Vector) (subset : ∀ key ∈ later, key ∈ keys) :
    let after := read provider (edit (read provider cached keys) index replacement).cached later
    after.requests = [] ∧ after.rows = later.map provider := by
  have hit : unseenKeys (cached ++ unseenKeys cached keys) later = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro key member
    obtain ⟨present, unseen⟩ := unseenKeys_membership.mp member
    apply unseen
    by_cases prior : key ∈ cached
    · exact List.mem_append_left _ prior
    · exact List.mem_append_right _ (unseenKeys_membership.mpr ⟨subset key present, prior⟩)
  simp [read, edit, hit, restoreOrder]

private def vectors (key : String) : Vector :=
  if key = "a" then [1, 2] else [3, 4]

private def fixture (id : String) (keys later : List String) (index : Nat) (increment : Int) : Lean.Json :=
  let first := read vectors [] keys
  let after := edit first index ((first.rows[index]?.getD []).map (· + increment))
  let again := read vectors after.cached later
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("keys", Lean.toJson keys), ("later", Lean.toJson later),
    ("index", Lean.toJson index), ("increment", Lean.toJson increment),
    ("edited", Lean.toJson after.rows), ("read", Lean.toJson again.rows),
    ("requests", Lean.toJson (first.requests ++ again.requests))]

def cases : Lean.Json := Lean.toJson [
  fixture "embed-duplicate-edit" ["b", "a", "b"] ["a", "b"] 0 10,
  fixture "embed-last-edit" ["a", "a", "b", "a"] ["a", "b", "b"] 3 (-2),
  fixture "embed-other-key" ["a", "b"] ["b", "a"] 1 4,
  fixture "embed-empty" [] [] 0 0]

end Embeddings

end OpenAIVec.NumericResults
