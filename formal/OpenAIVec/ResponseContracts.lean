import OpenAIVec.Execution

namespace OpenAIVec.ResponseContracts

open Lean

structure Scope where
  schema : String
  instructions : String
  deriving DecidableEq, BEq, ReflBEq, LawfulBEq, ToJson

abbrev Key := Scope × String
abbrev Entries := List (Key × Option String)

def work (scope : Scope) (blocked : List Key) (inputs : List String) : List Key :=
  OpenAIVec.Execution.unseenKeys blocked (inputs.map fun input => (scope, input))

theorem work_membership (scope : Scope) (blocked : List Key) (inputs : List String) (input : String) :
    (scope, input) ∈ work scope blocked inputs ↔ input ∈ inputs ∧ (scope, input) ∉ blocked := by
  simp [work, OpenAIVec.Execution.unseenKeys_membership, List.mem_map]

def results (scope : Scope) (entries : Entries) (inputs : List String) : List (Option (Option String)) :=
  inputs.map fun input => entries.lookup (scope, input)

theorem result_at_position (scope : Scope) (entries : Entries) (inputs : List String) (i : Nat) :
    (results scope entries inputs)[i]? =
      inputs[i]?.map (fun input => entries.lookup (scope, input)) := by
  simp [results]

theorem writing_isolated (scope other : Scope) (entries : Entries) (input : String) (value : Option String)
    (different : other ≠ scope) :
    results other (((scope, input), value) :: entries) [input] = results other entries [input] := by
  have unequal : ((other, input) : Key) ≠ (scope, input) := by simpa using different
  have differentKey : (((other, input) : Key) == (scope, input)) = false := beq_eq_false_iff_ne.mpr unequal
  simp [results, List.lookup, differentKey]

private def parseValue (key : Key) : Option String :=
  if key.2 = "none" then none else some (key.1.instructions ++ ":" ++ key.2)

private def parseStep (entries : Entries) (scope : Scope) (inputs : List String) : Entries × Json :=
  let owned := work scope (entries.map Prod.fst) inputs
  let next := entries ++ owned.map (fun key => (key, parseValue key))
  (next, Json.mkObj [("scope", toJson scope), ("inputs", toJson inputs),
    ("work", toJson (owned.map Prod.snd)), ("results", toJson ((results scope next inputs).map Option.join))])

private def parseCase (label : String) (operations : List (Scope × List String)) : Json :=
  let (_, trace) := operations.foldl (fun (entries, steps) (scope, inputs) =>
    let (next, obs) := parseStep entries scope inputs
    (next, steps.push obs)) (([] : Entries), (#[] : Array Json))
  Json.mkObj [("id", toJson label), ("steps", toJson trace)]

def parseCases : Json := Json.arr #[
  parseCase "parse-schema" [
    (⟨"summary", "extract"⟩, ["b", "none", "b"]),
    (⟨"abstract", "extract"⟩, ["b", "a", "none", "a"]),
    (⟨"summary", "extract"⟩, ["none", "b", "none"])],
  parseCase "parse-instructions" [
    (⟨"summary", "one"⟩, ["b", "none"]),
    (⟨"summary", "two"⟩, ["b", "none", "a", "b"]),
    (⟨"summary", "two"⟩, ["none", "a", "b", "b"])]]

structure Record where
  version : Nat
  schema : String
  value : String

def restore (rebuilt : String) (valid : String → Bool) (record : Record) : Option String :=
  if record.version = 1 ∧ record.schema = rebuilt ∧ valid record.value then some record.value else none

theorem restore_iff (rebuilt : String) (valid : String → Bool) (record : Record) :
    restore rebuilt valid record = some record.value ↔
      record.version = 1 ∧ record.schema = rebuilt ∧ valid record.value = true := by
  simp [restore]

private def recordCase (label : String) (record : Record) : Json :=
  Json.mkObj [("id", toJson label), ("version", toJson record.version), ("schema", toJson record.schema),
    ("value", toJson record.value), ("restored", toJson (restore "current" (· == "valid") record).isSome)]

def recordCases : Json := Json.arr #[
  recordCase "inferred-valid" ⟨1, "current", "valid"⟩,
  recordCase "inferred-version" ⟨2, "current", "valid"⟩,
  recordCase "inferred-schema" ⟨1, "other", "valid"⟩,
  recordCase "inferred-value" ⟨1, "current", "invalid"⟩]

structure Budget where
  maxTokens : Nat
  maxItems : Nat
  expectedPerItem : Nat
  outputCap : Nat
  feedbackReserve : Nat
  deriving ToJson

def estimate (budget : Budget) (items envelope instructions schema : Nat) : Nat :=
  envelope + instructions + schema + 32 + budget.feedbackReserve + max budget.outputCap (budget.expectedPerItem * items)

def admits (budget : Budget) (items envelope instructions schema : Nat) : Bool :=
  decide (0 < items ∧ items ≤ budget.maxItems ∧ estimate budget items envelope instructions schema ≤ budget.maxTokens)

theorem admits_iff (budget : Budget) (items envelope instructions schema : Nat) :
    admits budget items envelope instructions schema = true ↔
      0 < items ∧ items ≤ budget.maxItems ∧
      envelope + instructions + schema + 32 + budget.feedbackReserve +
        max budget.outputCap (budget.expectedPerItem * items) ≤ budget.maxTokens := by
  exact decide_eq_true_iff

theorem correction_replaces_reserve (budget : Budget) (items envelope amended schema : Nat) :
    estimate { budget with feedbackReserve := 0 } items envelope amended schema =
      envelope + amended + schema + 32 + max budget.outputCap (budget.expectedPerItem * items) := by
  simp [estimate]

private def envelopeCount (rows : List String) : Nat :=
  let messages := rows.zipIdx |>.map fun (text, id) =>
    Json.mkObj [("id", toJson id), ("body", toJson text)]
  let wire := (Json.mkObj [("user_messages", toJson messages)]).compress
  (wire.replace "},{" "|").length

private def budgetCase (label : String) (budget : Budget) (a b : String) : Json :=
  let accepted := admits budget 2 (envelopeCount [a, b]) 0 0
  let singleton := admits budget 1 (envelopeCount [a]) 0 0
  let batches : Option (List (List Nat)) :=
    if accepted then some [[0, 1]] else if singleton then some [[0], [1]] else none
  Json.mkObj [("id", toJson label), ("budget", toJson budget), ("rows", toJson [a, b]),
    ("batches", toJson batches)]

def budgetCases : Json :=
  let a := "福岡 \"😀\"\n"
  let b := "z"
  let base : Budget := ⟨0, 2, 8, 24, 4⟩
  let exact := estimate base 2 (envelopeCount [a, b]) 0 0
  let singleton := estimate base 1 (envelopeCount [a]) 0 0
  Json.arr #[
    budgetCase "response-exact" { base with maxTokens := exact } a b,
    budgetCase "response-over" { base with maxTokens := exact - 1 } a b,
    budgetCase "response-singleton-exact" { base with maxTokens := singleton } a b,
    budgetCase "response-singleton-over" { base with maxTokens := singleton - 1 } a b,
    budgetCase "response-item-limit" { base with maxTokens := exact, maxItems := 1 } a b,
    budgetCase "response-output-reserve" { base with maxTokens := exact, expectedPerItem := 16 } a b]

def cases : Json := Json.mkObj [
  ("PARSE", parseCases), ("INFERRED-CACHE", recordCases), ("RESP-BUDGET", budgetCases)]

end OpenAIVec.ResponseContracts
