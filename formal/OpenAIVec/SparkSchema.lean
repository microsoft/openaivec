import OpenAIVec.SchemaTasks.Tasks

namespace OpenAIVec.SparkSchema

open OpenAIVec.SchemaTasks

/-- Vary the five dimensions implicated in #284. Other sentiment fields
are fixed and valid. Use integer boundary probes for real-valued scores. -/
structure Sentiment where
  confidence : Int := 1
  emotions : List String := ["joy"]
  scores : List Int := [1]
  extra : Bool := false

def allowed : List String := ["joy", "sadness", "anger", "fear", "surprise", "disgust"]

def valid (input : Sentiment) : Prop :=
  input.extra = false ∧
  (0 ≤ input.confidence ∧ input.confidence ≤ 1) ∧
  (∀ e ∈ input.emotions, e ∈ allowed) ∧
  (∀ n ∈ input.scores, 0 ≤ n ∧ n ≤ 1) ∧
  input.emotions.length = input.scores.length

/-- The worker needs the cross-field validator in addition to the field
constraints. A JSON schema alone does not encode this last check. -/
def workerAccepts (input : Sentiment) : Bool :=
  !input.extra &&
  decide (0 ≤ input.confidence ∧ input.confidence ≤ 1) &&
  input.emotions.all (fun e => allowed.contains e) &&
  input.scores.all (fun n => decide (0 ≤ n ∧ n ≤ 1)) &&
  (input.emotions.length == input.scores.length)

theorem acceptance_preserved (input : Sentiment) : workerAccepts input = true ↔ valid input := by
  simp [workerAccepts, valid, List.all_eq_true, and_assoc]

/-- The JSON alias is used for lookup and the Python attribute for Arrow. -/
def render (codes : List String) (output : Option (String → String)) : List (String × Option String) :=
  codes.map fun code => (pythonTranslationAttribute code, output.map (· code))

theorem columns_preserved (codes : List String) (output : Option (String → String)) :
    (render codes output).map Prod.fst = codes.map pythonTranslationAttribute := by
  simp [render, Function.comp_def]

theorem missing_has_null_values (codes : List String) :
    (render codes none).map Prod.snd = List.replicate codes.length none := by
  induction codes with
  | nil => rfl
  | cons _ _ ih => simp [render, List.replicate_succ] at ih ⊢; exact ih

private def sentimentCase (id : String) (input : Sentiment) : Lean.Json :=
  let fields := [("sentiment", Lean.toJson "neutral"), ("confidence", Lean.toJson input.confidence),
    ("emotions", Lean.toJson input.emotions), ("emotion_scores", Lean.toJson input.scores),
    ("polarity", Lean.toJson (0 : Int)), ("subjectivity", Lean.toJson (0 : Int))]
  let extra := if input.extra then [("unexpected", Lean.toJson true)] else []
  Lean.Json.mkObj [("id", Lean.toJson id), ("body", Lean.Json.mkObj (fields ++ extra)),
    ("valid", Lean.toJson (workerAccepts input))]

private def translationCase (id : String) (present : Bool) : Lean.Json :=
  let codes := ["is", "en"]
  let text := fun code => if code == "is" then "já" else "yes"
  let output := if present then some text else none
  let body := if present then Lean.Json.mkObj (codes.map fun c => (c, Lean.toJson (text c))) else .null
  Lean.Json.mkObj [("id", Lean.toJson id), ("body", body), ("codes", Lean.toJson codes),
    ("expected", Lean.toJson (render codes output))]

def cases : Lean.Json := Lean.toJson [
  sentimentCase "spark-valid" {},
  sentimentCase "spark-unaligned" { scores := [] },
  sentimentCase "spark-bound" { confidence := 2 },
  sentimentCase "spark-emotion" { emotions := ["other"] },
  sentimentCase "spark-extra" { extra := true },
  translationCase "spark-alias" true,
  translationCase "spark-null" false]

end OpenAIVec.SparkSchema
