import OpenAIVec.Execution

namespace OpenAIVec.Polars

open Lean (Json toJson)
open OpenAIVec.Execution (restoreOrder unseenKeys)

inductive Failure where
  | arguments | format | preprocess | missing | collision | dtype
  | count | transport | ids | conversion | emptyInput | namespaceTaken
  deriving DecidableEq, Inhabited, Lean.ToJson

inductive Dtype where
  | string | null | other
  deriving DecidableEq, Lean.ToJson

/-- The first coordinate stands for all original row data, other than the selected input. -/
abbrev Row := Nat × Option String

structure Frame where
  columns : List String
  dtype : Dtype
  rows : List Row

structure Request where
  deferred : Bool := false
  column : String := "text"
  output : String := "out"
  argumentsValid : Bool := true
  formatValid : Bool := true

structure Output where
  columns : List String
  rows : List (Row × Option Json)

structure CoreReply where
  sent : List (List String)
  results : Except Failure (List (Option Json))

structure Trace where
  collects : Nat
  sent : List (List String)
  result : Except Failure Output

def localError (request : Request) : Option Failure :=
  if !request.argumentsValid then some .arguments
  else if !request.formatValid then some .format
  else none

def checkColumns (request : Request) (frame : Frame) : Except Failure Frame :=
  if request.column ∉ frame.columns then .error .missing
  else if request.output ∈ frame.columns then .error .collision
  else if frame.dtype ≠ .string ∧ frame.dtype ≠ .null then .error .dtype
  else .ok frame

def prepare (request : Request) (materialized : Option Frame) : Nat × Except Failure Frame :=
  match localError request with
  | some error => (0, .error error)
  | none => (if request.deferred then 1 else 0,
      match materialized with
      | none => .error .preprocess
      | some frame => checkColumns request frame)

def present (rows : List Row) : List String := rows.filterMap Prod.snd

def scatter : List Row → List (Option Json) → Option (List (Row × Option Json))
  | [], [] => some []
  | [], _ :: _ => none
  | row :: rest, values =>
    match row.2, values with
    | none, _ => (scatter rest values).map ((row, none) :: ·)
    | some _, value :: tail => (scatter rest tail).map ((row, value) :: ·)
    | some _, [] => none

def finish (request : Request) (frame : Frame) (convert : Json → Except Failure Json)
    (values : List (Option Json)) : Except Failure Output :=
  if values.length ≠ (present frame.rows).length then .error .count
  else
    match values.mapM (fun value => value.mapM convert) with
    | .error error => .error error
    | .ok converted =>
      match scatter frame.rows converted with
      | none => .error .count
      | some rows => .ok ⟨frame.columns ++ [request.output], rows⟩

def run (request : Request) (materialized : Option Frame) (core : List String → CoreReply)
    (convert : Json → Except Failure Json) : Trace :=
  let (collects, prepared) := prepare request materialized
  match prepared with
  | .error error => ⟨collects, [], .error error⟩
  | .ok frame =>
    let texts := present frame.rows
    let reply := if texts = [] then ⟨[], .ok []⟩ else core texts
    ⟨collects, reply.sent, reply.results >>= finish request frame convert⟩

theorem rejects_local_before_collect (request : Request) (source : Option Frame)
    (core : List String → CoreReply) (convert : Json → Except Failure Json) (error : Failure)
    (bad : localError request = some error) :
    run request source core convert = ⟨0, [], .error error⟩ := by
  simp [run, prepare, bad]

theorem lazy_collects_once (request : Request) (source : Option Frame)
    (core : List String → CoreReply) (convert : Json → Except Failure Json)
    (deferred : request.deferred = true) (valid : localError request = none) :
    (run request source core convert).collects = 1 := by
  cases h : (prepare request source).2 <;>
    simp_all [run, prepare]

theorem rejected_preprocessing_sends_nothing (request : Request) (source : Option Frame)
    (core : List String → CoreReply) (convert : Json → Except Failure Json) (collects : Nat) (error : Failure)
    (bad : prepare request source = (collects, .error error)) :
    run request source core convert = ⟨collects, [], .error error⟩ := by
  simp [run, bad]

theorem exact_column_checks (request : Request) (frame : Frame) :
    checkColumns request frame = .ok frame ↔
      request.column ∈ frame.columns ∧ request.output ∉ frame.columns ∧
      (frame.dtype = .string ∨ frame.dtype = .null) := by
  by_cases input : request.column ∈ frame.columns <;>
    by_cases output : request.output ∈ frame.columns <;>
    cases kind : frame.dtype <;> simp [checkColumns, input, output, kind]

private theorem scatter_for_lookup (rows : List Row) (lookup : String → Option Json) :
    scatter rows (restoreOrder lookup (present rows)) = some (rows.map fun row => (row, row.2.bind lookup)) := by
  induction rows with
  | nil => rfl
  | cons row rest ih =>
    obtain ⟨tag, input⟩ := row
    cases input <;> simp_all [present, restoreOrder, scatter, Option.bind]

theorem exact_scatter_at_position (rows : List Row) (lookup : String → Option Json) (index : Nat) :
    (scatter rows (restoreOrder lookup (present rows))).bind (·[index]?) =
      rows[index]?.map (fun row => (row, row.2.bind lookup)) := by
  simp [scatter_for_lookup]

theorem scatter_accepts_exact_count (rows : List Row) (values : List (Option Json)) :
    (scatter rows values).isSome = true ↔ values.length = (present rows).length := by
  induction rows generalizing values with
  | nil => cases values <;> simp [scatter, present]
  | cons row rest ih =>
    obtain ⟨tag, input⟩ := row
    cases input <;> cases values <;> simp_all [scatter, present]

theorem no_texts_skip_core (request : Request) (source : Option Frame) (frame : Frame)
    (core : List String → CoreReply) (convert : Json → Except Failure Json)
    (collects : Nat) (prepared : prepare request source = (collects, .ok frame))
    (empty : present frame.rows = []) :
    run request source core convert =
      ⟨collects, [], .ok ⟨frame.columns ++ [request.output], frame.rows.map fun row => (row, none)⟩⟩ := by
  have scatterNull : scatter frame.rows [] = some (frame.rows.map fun row => (row, none)) := by
    simpa [empty, restoreOrder] using scatter_for_lookup frame.rows (fun _ => none)
  simp [run, prepared, empty]
  change finish request frame convert [] = _
  have convertsNothing : List.mapM (fun (value : Option Json) => value.mapM convert) [] = .ok [] := rfl
  simp [finish, empty, convertsNothing, scatterNull]

/-- One-input batches with no provider splitting or retry. Not a real-request bound. -/
def singletonBatches (seen inputs : List String) : List (List String) :=
  (unseenKeys seen inputs).map fun key => [key]

theorem singleton_first_fresh (seen : List String) (key : String) (rest : List String)
    (fresh : key ∉ seen) :
    singletonBatches seen (key :: rest) = [key] :: singletonBatches (key :: seen) rest := by
  simp [singletonBatches, unseenKeys, fresh]

theorem singleton_skips_seen (seen : List String) (key : String) (rest : List String)
    (duplicate : key ∈ seen) :
    singletonBatches seen (key :: rest) = singletonBatches seen rest := by
  simp [singletonBatches, unseenKeys, duplicate]

theorem singleton_work_is_ordered_unique (inputs : List String) :
    (singletonBatches [] inputs).flatten.Nodup ∧
    (singletonBatches [] inputs).flatten.Sublist inputs ∧
    ∀ key, key ∈ (singletonBatches [] inputs).flatten ↔ key ∈ inputs := by
  have flatten_singletons (keys : List String) : (keys.map fun key => [key]).flatten = keys := by
    induction keys with
    | nil => rfl
    | cons key rest ih => simp [ih]
  simp only [singletonBatches, flatten_singletons]
  exact ⟨Execution.unseenKeys_unique [] inputs, Execution.unseenKeys_is_sublist [] inputs,
    Execution.firstOccurrences_preserve_keys inputs⟩

theorem count_mismatch_never_appends (request : Request) (frame : Frame)
    (convert : Json → Except Failure Json) (values : List (Option Json))
    (wrong : values.length ≠ (present frame.rows).length) :
    finish request frame convert values = .error .count := by
  simp [finish, wrong]

theorem conversion_failure_never_appends (request : Request) (frame : Frame)
    (convert : Json → Except Failure Json) (values : List (Option Json)) (error : Failure)
    (correct : values.length = (present frame.rows).length)
    (failed : values.mapM (fun value => value.mapM convert) = .error error) :
    finish request frame convert values = .error error := by
  simp [finish, correct, failed]

theorem no_partial_result_on_core_error (request : Request) (source : Option Frame)
    (frame : Frame) (core : List String → CoreReply) (convert : Json → Except Failure Json)
    (collects : Nat) (prepared : prepare request source = (collects, .ok frame))
    (work : present frame.rows ≠ []) (error : Failure)
    (failed : (core (present frame.rows)).results = .error error) :
    run request source core convert = ⟨collects, (core (present frame.rows)).sent, .error error⟩ := by
  simp [run, prepared, work, failed]
  rfl

private theorem scatter_retains_source (rows : List Row) (values : List (Option Json))
    (aligned : List (Row × Option Json)) (success : scatter rows values = some aligned) :
    aligned.map Prod.fst = rows := by
  induction rows generalizing values aligned with
  | nil => cases values <;> simp_all [scatter]
  | cons row rest ih =>
    obtain ⟨tag, input⟩ := row
    cases input <;> cases values <;> simp_all [scatter, Option.map_eq_some_iff]
    all_goals
      obtain ⟨tail, h, rfl⟩ := success
      simp [ih _ _ h]

theorem append_retains_source (request : Request) (frame : Frame)
    (convert : Json → Except Failure Json) (values : List (Option Json)) (output : Output)
    (success : finish request frame convert values = .ok output) :
    output.columns = frame.columns ++ [request.output] ∧ output.rows.map Prod.fst = frame.rows := by
  unfold finish at success
  split at success
  · contradiction
  · cases h : values.mapM (fun value => value.mapM convert) with
    | error error => simp [h] at success
    | ok converted =>
      cases aligned : scatter frame.rows converted with
      | none => simp [h, aligned] at success
      | some rows =>
        simp [h, aligned] at success
        subst output
        exact ⟨rfl, scatter_retains_source frame.rows converted rows aligned⟩

def register (dataFrameTaken lazyFrameTaken : Bool) : (Bool × Bool) × Option Failure :=
  if dataFrameTaken || lazyFrameTaken then ((dataFrameTaken, lazyFrameTaken), some .namespaceTaken)
  else ((true, true), none)

theorem namespace_collision_leaves_both_unchanged (dataFrameTaken lazyFrameTaken : Bool)
    (conflict : (dataFrameTaken || lazyFrameTaken) = true) :
    register dataFrameTaken lazyFrameTaken = ((dataFrameTaken, lazyFrameTaken), some .namespaceTaken) := by
  simp [register, conflict]

theorem free_namespaces_install_together : register false false = ((true, true), none) := rfl

private structure Probe where
  id : String
  rows : List (Option String) := []
  deferred : Bool := false
  operation : String := "responses"
  column : String := "text"
  output : String := "out"
  format : String := "text"
  dtype : Dtype := .string
  dropRow : Option Nat := none
  badPlan : Bool := false
  badColumn : Bool := false
  fault : String := ""

private def encodeOutput : Except Failure Output → Json
  | .error error => Json.mkObj [("error", toJson error)]
  | .ok result => Json.mkObj [("columns", toJson result.columns),
      ("rows", toJson (result.rows.map fun ((tag, text), value) => [toJson tag, toJson text, toJson value]))]

/-- Deterministic fake provider for comparison only; input lists are in provider send order. -/
private def fakeCore (probe : Probe) (inputs : List String) : CoreReply :=
  let planned := singletonBatches [] inputs
  let keys := planned.flatten
  if probe.operation = "embeddings" ∧ "" ∈ keys then
    ⟨(keys.takeWhile (· != "")).map (fun key => [key]), .error .emptyInput⟩
  else if (probe.fault = "ids" ∨ probe.fault = "transport") ∧ "a" ∈ keys then
    ⟨((keys.takeWhile (· != "a")) ++ ["a"]).map (fun key => [key]),
      .error (if probe.fault = "ids" then .ids else .transport)⟩
  else
    let lookup (text : String) : Option Json :=
      if probe.operation = "embeddings" then some (toJson [text.toList.head!.toNat, text.length])
      else if text = "no-parse" then none
      else if probe.format = "struct" then
        some (Json.mkObj [("label", toJson (if text = "empty-fields" then none else some text))])
      else some (toJson text.toUpper)
    let restored := restoreOrder lookup inputs
    let adjusted := if probe.fault = "short" then restored.dropLast
      else if probe.fault = "long" then restored ++ [none] else restored
    ⟨planned, .ok adjusted⟩

private def probeJson (probe : Probe) : Json :=
  let rows := (probe.rows.zipIdx.map fun (text, tag) => (tag, text)).filter fun row => some row.1 != probe.dropRow
  let frame : Frame := ⟨["tag", "text"], probe.dtype, rows⟩
  let request : Request := ⟨probe.deferred, probe.column, probe.output, !probe.badColumn,
    probe.format != "unsupported"⟩
  let trace := run request (if probe.badPlan then none else some frame) (fakeCore probe)
    (fun value => if probe.fault = "overflow" then .error .conversion else .ok value)
  Json.mkObj [("id", toJson probe.id), ("rows", toJson probe.rows), ("deferred", toJson probe.deferred),
    ("operation", toJson probe.operation), ("column", toJson probe.column), ("output", toJson probe.output),
    ("format", toJson probe.format), ("dtype", toJson probe.dtype), ("dropRow", toJson probe.dropRow),
    ("badPlan", toJson probe.badPlan), ("badColumn", toJson probe.badColumn), ("fault", toJson probe.fault),
    ("expected", Json.mkObj [("collects", toJson trace.collects), ("sent", toJson trace.sent),
      ("result", encodeOutput trace.result)])]

private def namespaceProbe (id : String) (dataFrameTaken lazyFrameTaken : Bool) : Json :=
  let ((dataFrame, lazyFrame), error) := register dataFrameTaken lazyFrameTaken
  Json.mkObj [("id", toJson id), ("dataFrameTaken", toJson dataFrameTaken), ("lazyFrameTaken", toJson lazyFrameTaken),
    ("expected", Json.mkObj [("dataFrame", toJson dataFrame), ("lazyFrame", toJson lazyFrame),
      ("error", toJson error)])]

def cases : List (String × Json) := [
  ("POLARS-001", toJson ([
    { id := "lazy-filter", rows := [some "b", some "filtered", none, some "a", some "b"],
      deferred := true, dropRow := some 1 },
    { id := "lazy-invalid-plan", rows := [some "b"], deferred := true, badPlan := true },
    { id := "lazy-local-rejection", rows := [some "b"], deferred := true, badColumn := true }
  ].map probeJson)),
  ("POLARS-002", toJson ([
    { id := "zero-rows", operation := "embeddings" },
    { id := "all-null", deferred := true, operation := "task", rows := [none, none], dtype := .null },
    { id := "literal-strings", rows := [some "", some " ", none, some "b", some ""] },
    { id := "embedding-empty", operation := "embeddings", rows := [some "b", none, some "", some "a"] }
  ].map probeJson)),
  ("POLARS-003", toJson ([
    { id := "missing-column", deferred := true, column := "missing", rows := [some "a"] },
    { id := "output-collision", output := "tag" },
    { id := "bad-dtype", dtype := .other, rows := [some "23"] },
    { id := "bad-format", deferred := true, operation := "task", format := "unsupported" },
    { id := "structured-null", operation := "task", format := "struct",
      rows := [none, some "empty-fields", some "value", some "no-parse"] }
  ].map probeJson)),
  ("POLARS-004", toJson ([
    { id := "responses-order", rows := [some "b", none, some "a", some "b"] },
    { id := "task-order", deferred := true, operation := "task", rows := [some "b", none, some "a", some "b"] },
    { id := "embeddings-order", operation := "embeddings", rows := [some "b", none, some "a", some "b"] }
  ].map probeJson)),
  ("POLARS-005", toJson ([
    { id := "short-core-results", fault := "short", rows := [some "b", none, some "a", some "b"] },
    { id := "long-core-results", fault := "long", rows := [some "b", none, some "a", some "b"] },
    { id := "response-id-failure", fault := "ids", rows := [some "b", some "a", some "c"] },
    { id := "transport-failure", fault := "transport", rows := [some "b", some "a", some "c"] },
    { id := "conversion-failure", fault := "overflow", format := "overflow", rows := [some "b", some "a"] },
    { id := "no-parsed-response", rows := [some "b", some "no-parse", none, some "no-parse"] }
  ].map probeJson)),
  ("POLARS-006", toJson [namespaceProbe "namespace-eager-taken" true false,
    namespaceProbe "namespace-lazy-taken" false true, namespaceProbe "namespace-free" false false])]

end OpenAIVec.Polars
