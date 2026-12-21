import OpenAIVec.Execution

namespace OpenAIVec.TypedKeys

open OpenAIVec.Execution

variable {Key Identity Value : Type}

/-- Hits and keys owned by other calls are excluded by persistent identity. -/
def plan [DecidableEq Identity] (encode : Key → Identity) (blocked inputs : List Key) : List Identity :=
  unseenKeys (blocked.map encode) (inputs.map encode)

/-- Lossless encoding prevents another key from hiding work, including in-flight work. -/
theorem work_membership [DecidableEq Identity] (encode : Key → Identity)
    (faithful : Function.Injective encode) (blocked inputs : List Key) (key : Key) :
    encode key ∈ plan encode blocked inputs ↔ key ∈ inputs ∧ key ∉ blocked := by
  simp [plan, unseenKeys_membership, List.mem_map, faithful.eq_iff]

/-- At return, resolve every original input position using its persistent identity. -/
def restore (encode : Key → Identity) (lookup : Identity → Value) (inputs : List Key) : List Value :=
  (inputs.map encode).map lookup

theorem restore_alignment (encode : Key → Identity) (lookup : Identity → Value)
    (inputs : List Key) (index : Nat) :
    (restore encode lookup inputs)[index]? = inputs[index]?.map (fun key => lookup (encode key)) := by
  simp [restore, Function.comp_def]

/-- In this finite corpus, distinct Python literals denote distinct typed identities.
The adapter parses the literals and the mapper observes the original key via repr. -/
private def fixture (label : String) (hits busy inputs : List String) : Lean.Json :=
  Lean.Json.mkObj [
    ("id", Lean.toJson label), ("hits", Lean.toJson hits), ("busy", Lean.toJson busy),
    ("inputs", Lean.toJson inputs), ("work", Lean.toJson (plan id (hits ++ busy) inputs)),
    ("expected", Lean.toJson (restore id id inputs))]

def cases : Lean.Json :=
  Lean.Json.arr #[
    fixture "keys-cold" [] [] ["1", "True", "1.0", "1", "'1'", "b'1'", "True"],
    fixture "keys-warm" ["1", "True", "1.0"] [] ["True", "1.0", "1", "True"],
    fixture "keys-zero" ["0.0"] [] ["-0.0", "0.0", "0", "False"],
    fixture "keys-nested" [] [] ["((True,),)", "((1,),)", "((1.0,),)", "((True,),)"],
    fixture "keys-overlap" ["1"] ["True"] ["1", "1.0", "True", "1.0"]]

end OpenAIVec.TypedKeys
