import OpenAIVec.SchemaTasks.Shape

namespace OpenAIVec.Bounds

open OpenAIVec.SchemaTasks

/-- Integers after exact decoding. The adapter must reject ambiguous bounds
before calling this model. Nullability is independent of field presence. -/
def ordered (lo hi : Option Int) : Bool :=
  lo.all fun a => hi.all fun b => decide (a ≤ b)

def check (lo hi : Option Int) (nullable : Bool) : Option Int → Bool
  | none => nullable
  | some x => (lo.all fun a => decide (a ≤ x)) && (hi.all fun b => decide (x ≤ b))

theorem check_exact (lo hi : Option Int) (nullable : Bool) (x : Int) :
    check lo hi nullable (some x) = true ↔ Accepts (.integer lo hi) (.integer x) := by
  constructor
  · intro ok
    cases lo <;> cases hi <;> simp [check] at ok <;> apply Accepts.integer <;> simp_all
  · intro accepted
    cases accepted with
    | integer _ lower upper => cases lo <;> cases hi <;> simp_all [check]

theorem reversed_rejected (lo hi : Int) (reversed : hi < lo) :
    ordered (some lo) (some hi) = false := by
  simp [ordered]; omega

theorem tight_interval (n : Int) (nullable : Bool) (x : Int) :
    check (some n) (some n) nullable (some x) = true ↔ x = n := by
  simp [check]; omega

theorem null_iff_nullable (lo hi : Option Int) (nullable : Bool) :
    check lo hi nullable none = nullable := rfl

private def fixture (id : String) (lo hi : Option Int) (nullable : Bool) (center : Int) : Lean.Json :=
  let values := [some (center - 1), some center, some (center + 1), none]
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("lo", Lean.toJson lo), ("hi", Lean.toJson hi),
    ("nullable", Lean.toJson nullable), ("build", Lean.toJson (ordered lo hi)),
    ("values", Lean.toJson values), ("accept", Lean.toJson (values.map (check lo hi nullable)))]

def cases : Lean.Json :=
  let edge : Int := 2^53
  let huge : Int := 2^127 + 1
  Lean.toJson [
    fixture "bounds-min" (some (edge+1)) none false (edge+1),
    fixture "bounds-max" none (some (edge+3)) true (edge+3),
    fixture "bounds-neg-min" (some (-edge-3)) none true (-edge-3),
    fixture "bounds-neg-max" none (some (-edge-1)) false (-edge-1),
    fixture "bounds-edge" (some edge) (some edge) true edge,
    fixture "bounds-large" (some huge) (some huge) false huge,
    fixture "bounds-reversed" (some (edge+1)) (some edge) false edge,
    fixture "bounds-unbounded" none none true 0]

end OpenAIVec.Bounds
