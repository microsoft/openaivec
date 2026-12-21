import Lean

namespace OpenAIVec.Uploads

/-- A single temporary document. The provider must return an ID before cleanup
is possible. Prediction includes at most one correction in the comparison cases. -/
inductive Prediction where
  | ok | sizeError | corrected | invalid | cancelled

inductive Outcome where
  | success | sizeError | validationFailed | cancelled | uploadFailed | deleteFailed
deriving DecidableEq

inductive Event where
  | predict (id : String)
  | delete (id : String)

structure Trace where
  events : List Event
  outcome : Outcome

def Trace.deletes (t : Trace) : List String :=
  t.events.filterMap fun e => match e with
    | .delete id => some id
    | .predict _ => none

/-- Only a size failure of the prediction is eligible for cache bisection.
The mapper must separately check item count and split depth. -/
def splittable : Outcome → Bool
  | .sizeError => true
  | _ => false

def predict (id : String) : Prediction → Trace
  | .ok => ⟨[.predict id], .success⟩
  | .sizeError => ⟨[.predict id], .sizeError⟩
  | .corrected => ⟨[.predict id, .predict id], .success⟩
  | .invalid => ⟨[.predict id, .predict id], .validationFailed⟩
  | .cancelled => ⟨[.predict id], .cancelled⟩

def run (issued : Option String) (result : Prediction) (deleteFailed : Bool) : Trace :=
  match issued with
  | none => ⟨[], .uploadFailed⟩
  | some id =>
    let response := predict id result
    ⟨response.events ++ [.delete id], if deleteFailed then .deleteFailed else response.outcome⟩

theorem issued_file_gets_one_delete (fileId : String) (result : Prediction) (failed : Bool) :
    (run (some fileId) result failed).deletes = [fileId] := by
  cases result <;> rfl

theorem cleanup_failure_is_terminal (fileId : String) (result : Prediction) :
    (run (some fileId) result true).outcome = .deleteFailed ∧
    splittable (run (some fileId) result true).outcome = false := by
  exact ⟨rfl, rfl⟩

theorem upload_failure_never_splits (result : Prediction) (failed : Bool) :
    (run none result failed).events = [] ∧ splittable (run none result failed).outcome = false := by
  exact ⟨rfl, rfl⟩

theorem only_prediction_size_may_split (issued : Option String) (result : Prediction) (failed : Bool) :
    splittable (run issued result failed).outcome = true ↔
      issued.isSome = true ∧ result = .sizeError ∧ failed = false := by
  cases issued <;> cases result <;> cases failed <;> simp [splittable, run, predict]

private def status : Outcome → String
  | .success => "success"
  | .sizeError => "prediction"
  | .validationFailed => "validation"
  | .cancelled => "cancel"
  | .uploadFailed => "upload"
  | .deleteFailed => "delete"

private def fixture (id : String) (issued : Option String) (result : Prediction) (failed : Bool) : Lean.Json :=
  let trace := run issued result failed
  let events := trace.events.map fun e => match e with
    | .predict fileId => ("predict", fileId)
    | .delete fileId => ("delete", fileId)
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("issued", Lean.toJson issued), ("deleteFailed", Lean.toJson failed),
    ("prediction", Lean.toJson (if let .corrected := result then "corrected" else status (predict "" result).outcome)),
    ("events", Lean.toJson events), ("outcome", Lean.toJson (status trace.outcome))]

def cases : Lean.Json := Lean.toJson [
  fixture "upload-ok" (some "doc-1") .ok false,
  fixture "upload-failed" none .ok false,
  fixture "upload-prediction" (some "doc-2") .sizeError false,
  fixture "upload-correction" (some "doc-3") .corrected false,
  fixture "upload-validation" (some "doc-4") .invalid false,
  fixture "upload-delete" (some "doc-5") .ok true,
  fixture "upload-both" (some "doc-6") .sizeError true,
  fixture "upload-cancel" (some "doc-7") .cancelled false,
  fixture "upload-cancel-delete" (some "doc-8") .cancelled true]

end OpenAIVec.Uploads
