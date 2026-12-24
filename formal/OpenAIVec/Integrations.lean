import Std
import Lean.Data.Json

set_option autoImplicit false

namespace OpenAIVec.Integrations

abbrev Rows (Label Value : Type) := List (Label × Value)

/-- Adapter layout is represented by a positional map over a labelled row sequence. -/
def mapRows {Label Input Output : Type} (f : Input → Output)
    (rows : Rows Label Input) : Rows Label Output :=
  rows.map fun (label, input) => (label, f input)

theorem mapRows_preserves_labels {Label Input Output : Type} (f : Input → Output)
    (rows : Rows Label Input) : (mapRows f rows).map Prod.fst = rows.map Prod.fst := by
  simp [mapRows, List.map_map, Function.comp_def]

theorem mapRows_preserves_cardinality {Label Input Output : Type} (f : Input → Output)
    (rows : Rows Label Input) : (mapRows f rows).length = rows.length := by
  simp [mapRows]

theorem mapRows_at_position {Label Input Output : Type} (f : Input → Output)
    (rows : Rows Label Input) (position : Nat) :
    (mapRows f rows)[position]? = rows[position]?.map (fun (label, input) => (label, f input)) := by
  simp [mapRows]

namespace EmbeddingColumns

structure Layout (Value : Type) where
  values : List Value
  ends : List Nat
  valid : List Bool

def packFrom {Value : Type} (start : Nat) : List (Option (List Value)) → Layout Value
  | [] => ⟨[], [], []⟩
  | row :: rest =>
    let values := row.getD []
    let stop := start + values.length
    let tail := packFrom stop rest
    ⟨values ++ tail.values, stop :: tail.ends, row.isSome :: tail.valid⟩

def readFrom {Value : Type} (start : Nat) (values : List Value) :
    List Nat → List Bool → List (Option (List Value))
  | stop :: ends, valid :: flags =>
    let size := stop - start
    (if valid then some (values.take size) else none) ::
      readFrom stop (values.drop size) ends flags
  | _, _ => []

theorem read_packFrom {Value : Type} (rows : List (Option (List Value))) (start : Nat) :
    let layout := packFrom start rows
    readFrom start layout.values layout.ends layout.valid = rows := by
  induction rows generalizing start with
  | nil => rfl
  | cons row rest ih =>
    cases row <;> simp [packFrom, readFrom, ih]

theorem row_ends_in_buffer {Value : Type} (rows : List (Option (List Value))) (start : Nat) :
    ∀ offset ∈ (packFrom start rows).ends,
      start ≤ offset ∧ offset ≤ start + (packFrom start rows).values.length := by
  induction rows generalizing start with
  | nil => simp [packFrom]
  | cons row rest ih =>
    intro offset belongs
    simp only [packFrom, List.mem_cons, List.length_append] at belongs ⊢
    rcases belongs with rfl | later
    · omega
    · obtain ⟨lower, upper⟩ := ih (start + (row.getD []).length) offset later
      omega

private def fixtureVectors : List (String × List Int) :=
  [("wide", [2, -3, 5]), ("empty", []), ("short", [1])]

private def embeddingCase (name : String) (inputs : List (Option String)) : Lean.Json :=
  let rows := inputs.map (fun text => text.map (fun key => (fixtureVectors.lookup key).getD []))
  let layout := packFrom 0 rows
  Lean.Json.mkObj [
    ("id", Lean.toJson name),
    ("inputs", Lean.toJson inputs),
    ("vectors", Lean.Json.mkObj (fixtureVectors.map (fun (key, vector) => (key, Lean.toJson vector)))),
    ("expected", Lean.toJson (readFrom 0 layout.values layout.ends layout.valid)),
    ("batches", Lean.toJson ((inputs.filterMap id).eraseDups.map (fun key => [key])))]

def cases : Lean.Json := Lean.Json.arr #[
  embeddingCase "embedding-zero-rows" [],
  embeddingCase "embedding-all-null" [none, none],
  embeddingCase "embedding-mixed-width-duplicates"
    [none, some "wide", some "empty", none, some "short", some "wide", some "empty", none]]

end EmbeddingColumns

namespace Pandas

/-- Consume one prediction per missing position. A parsed null or a missing response is `none`. -/
def fill {Label Value : Type} : Rows Label (Option Value) → List (Option Value) → Rows Label (Option Value)
  | [], _ => []
  | (label, some value) :: tail, predictions => (label, some value) :: fill tail predictions
  | (label, none) :: tail, prediction :: predictions => (label, prediction) :: fill tail predictions
  | (label, none) :: tail, [] => (label, none) :: fill tail []

theorem fill_preserves_labels {Label Value : Type} (rows : Rows Label (Option Value))
    (predictions : List (Option Value)) : (fill rows predictions).map Prod.fst = rows.map Prod.fst := by
  induction rows generalizing predictions with
  | nil => rfl
  | cons row tail ih =>
    rcases row with ⟨label, value⟩
    cases value <;> cases predictions <;> simp [fill, ih]

theorem fill_preserves_present_at_position {Label Value : Type}
    (rows : Rows Label (Option Value)) (predictions : List (Option Value))
    (label : Label) (value : Value) (position : Nat)
    (present : rows[position]? = some (label, some value)) :
    (fill rows predictions)[position]? = some (label, some value) := by
  induction rows generalizing predictions position with
  | nil => simp at present
  | cons row tail ih =>
    rcases row with ⟨rowLabel, rowValue⟩
    cases position with
    | zero =>
      simp at present
      rcases present with ⟨rfl, rfl⟩
      rfl
    | succ position =>
      cases rowValue <;> cases predictions <;> simpa [fill] using ih _ _ present

theorem fill_no_predictions {Label Value : Type} (rows : Rows Label (Option Value)) :
    fill rows [] = rows := by
  induction rows with
  | nil => rfl
  | cons row tail ih =>
    rcases row with ⟨label, value⟩
    cases value <;> simp [fill, ih]

theorem fill_skips_known_row_with_duplicate_label :
    fill [(7, none), (7, some 42), (7, none), (7, none)] [some 10, none, some 30] =
      [(7, some 10), (7, some 42), (7, none), (7, some 30)] := rfl

structure Budget where
  count : Nat
  characters : Nat
  tokens : Nat
  deriving DecidableEq

def defaultBudget : Budget := ⟨8, 6000, 1500⟩

structure Example where
  input : String
  output : String
  characters : Nat
  tokens : Nat
  deriving DecidableEq

def Budget.allows (remaining : Budget) (candidate : Example) : Prop :=
  0 < remaining.count ∧ candidate.characters ≤ remaining.characters ∧ candidate.tokens ≤ remaining.tokens

instance (remaining : Budget) (candidate : Example) : Decidable (remaining.allows candidate) :=
  inferInstanceAs (Decidable (0 < remaining.count ∧ candidate.characters ≤ remaining.characters ∧
    candidate.tokens ≤ remaining.tokens))

def Budget.spend (remaining : Budget) (candidate : Example) : Budget :=
  ⟨remaining.count - 1, remaining.characters - candidate.characters, remaining.tokens - candidate.tokens⟩

/-- Costs include the caller's character allowance and estimated serialized XML token allowance. -/
def selectExamples (remaining : Budget) (seen : List (String × String)) : List Example → List Example
  | [] => []
  | candidate :: candidates =>
    let key := (candidate.input, candidate.output)
    if key ∉ seen ∧ remaining.allows candidate then
      candidate :: selectExamples (remaining.spend candidate) (key :: seen) candidates
    else
      selectExamples remaining seen candidates

theorem selected_examples_fit_all_budgets (budget : Budget) (seen : List (String × String))
    (candidates : List Example) :
    let selected := selectExamples budget seen candidates
    selected.length ≤ budget.count ∧ (selected.map Example.characters).sum ≤ budget.characters ∧
      (selected.map Example.tokens).sum ≤ budget.tokens := by
  dsimp
  induction candidates generalizing budget seen with
  | nil => simp [selectExamples]
  | cons candidate candidates ih =>
    simp only [selectExamples]
    split
    · rename_i admitted
      obtain ⟨_, hCount, hCharacters, hTokens⟩ := admitted
      obtain ⟨count, characters, tokens⟩ :=
        ih (budget.spend candidate) ((candidate.input, candidate.output) :: seen)
      simp [Budget.spend] at count characters tokens
      simp only [List.length_cons, List.map_cons, List.sum_cons, Budget.spend]
      omega
    · exact ih budget seen

theorem selected_examples_exclude_seen_pairs (budget : Budget) (seen : List (String × String))
    (candidates : List Example) (entry : Example) (selected : entry ∈ selectExamples budget seen candidates) :
    (entry.input, entry.output) ∉ seen := by
  induction candidates generalizing budget seen with
  | nil => simp [selectExamples] at selected
  | cons candidate candidates ih =>
    simp only [selectExamples] at selected
    split at selected
    · rename_i admitted
      rcases List.mem_cons.mp selected with same | later
      · subst entry
        exact admitted.1
      · exact fun already => ih _ _ later (List.mem_cons_of_mem _ already)
    · exact ih _ _ selected

theorem selected_examples_do_not_repeat_pairs (budget : Budget) (seen : List (String × String))
    (candidates : List Example) :
    (selectExamples budget seen candidates).Pairwise (fun a b => (a.input, a.output) ≠ (b.input, b.output)) := by
  induction candidates generalizing budget seen with
  | nil => simp [selectExamples]
  | cons candidate candidates ih =>
    simp only [selectExamples]
    split
    · apply List.pairwise_cons.mpr
      constructor
      · intro b inside same
        exact selected_examples_exclude_seen_pairs _ _ _ _ inside (by simp [same])
      · exact ih _ _
    · exact ih _ _

theorem zero_example_budget_uses_no_examples (budget : Budget) (seen : List (String × String))
    (candidates : List Example) (zero : budget.count = 0) : selectExamples budget seen candidates = [] := by
  have count := (selected_examples_fit_all_budgets budget seen candidates).1
  rwa [zero, Nat.le_zero, List.length_eq_zero_iff] at count

end Pandas

namespace DuckDB

/-- Compact SQL NULLs before calling the provider, then scatter by the original positions. -/
def scatter {Input Output : Type} : List (Option Input) → List (Option Output) → List (Option Output)
  | [], _ => []
  | none :: tail, predictions => none :: scatter tail predictions
  | some _ :: tail, prediction :: predictions => prediction :: scatter tail predictions
  | some _ :: tail, [] => none :: scatter tail []

theorem scatter_preserves_cardinality {Input Output : Type} (inputs : List (Option Input))
    (predictions : List (Option Output)) : (scatter inputs predictions).length = inputs.length := by
  induction inputs generalizing predictions with
  | nil => rfl
  | cons input tail ih => cases input <;> cases predictions <;> simp [scatter, ih]

theorem packed_predictions_return_to_original_positions {Input Output : Type} (f : Input → Option Output)
    (inputs : List (Option Input)) :
    scatter inputs ((inputs.filterMap id).map f) = inputs.map (fun input => input.bind f) := by
  induction inputs with
  | nil => rfl
  | cons input tail ih => cases input <;> simp [scatter, ih]

theorem null_only_batch_stays_null {Input Output : Type} (count : Nat) (predictions : List (Option Output)) :
    scatter (List.replicate count (none : Option Input)) predictions = List.replicate count none := by
  induction count with
  | zero => rfl
  | succ count ih => simp [List.replicate_succ, scatter, ih]

def nonNullSample {Input : Type} (limit : Nat) (rows : List (Option Input)) : List Input :=
  (rows.filterMap id).take limit

theorem schema_sample_is_bounded {Input : Type} (limit : Nat) (rows : List (Option Input)) :
    (nonNullSample limit rows).length ≤ limit := by
  simpa [nonNullSample] using Nat.min_le_left limit (rows.filterMap id).length

theorem schema_sample_contains_only_present_values {Input : Type} (limit : Nat) (rows : List (Option Input))
    (value : Input) (sampled : value ∈ nonNullSample limit rows) : some value ∈ rows := by
  have present := List.mem_of_mem_take sampled
  simpa [List.mem_filterMap] using present

theorem schema_sample_filters_before_limiting :
    nonNullSample 2 [none, some 1, none, some 2, some 3] = [1, 2] := rfl

/-- SQL scores are computed by DuckDB. Abstract here to totally ordered scores. -/
def descendingScore {Target : Type} (a b : Target × Int) : Bool := decide (b.2 ≤ a.2)

def topK {Target : Type} (limit : Nat) (candidates : List (Target × Int)) : List (Target × Int) :=
  (candidates.mergeSort descendingScore).take limit

theorem topK_matches_limit_or_target_count {Target : Type} (limit : Nat) (candidates : List (Target × Int)) :
    (topK limit candidates).length = min limit candidates.length := by
  simp [topK]

theorem topK_descending {Target : Type} (limit : Nat) (candidates : List (Target × Int)) :
    (topK limit candidates).Pairwise (fun a b => b.2 ≤ a.2) := by
  have trans (a b c : Target × Int) (hab : descendingScore a b) (hbc : descendingScore b c) :
      descendingScore a c := by
    simp only [descendingScore, decide_eq_true_eq] at *
    exact Int.le_trans hbc hab
  have total (a b : Target × Int) : descendingScore a b || descendingScore b a := by
    simp [descendingScore]
    omega
  have sorted := List.pairwise_mergeSort trans total candidates
  have taken := List.Pairwise.sublist (List.take_sublist limit _) sorted
  simpa [topK, descendingScore] using taken

def rankQueries {Query Target : Type} (limit : Nat) (queries : List Query)
    (candidates : Query → List (Target × Int)) : List (Nat × Query × List (Target × Int)) :=
  (queries.zipIdx 1).map fun (query, id) => (id, query, topK limit (candidates query))

theorem query_rank_uses_one_based_position {Query Target : Type} (limit : Nat) (queries : List Query)
    (candidates : Query → List (Target × Int)) (position : Nat) :
    (rankQueries limit queries candidates)[position]? =
      queries[position]?.map (fun query => (1 + position, query, topK limit (candidates query))) := by
  simp [rankQueries, List.getElem?_zipIdx, Option.map_map, Function.comp_def, Nat.add_comm]

theorem duplicate_query_text_has_independent_ranks :
    rankQueries 1 [("same", 0), ("same", 1)]
      (fun query => [("first", if query.2 = 0 then 10 else 0), ("second", if query.2 = 1 then 10 else 0)]) =
      [(1, ("same", 0), [("first", 10)]), (2, ("same", 1), [("second", 10)])] := by
  simp [rankQueries, topK, descendingScore]

def escapeIdentifier (name : List Char) : List Char :=
  name.flatMap fun c => if c = '"' then ['"', '"'] else [c]

def quoteIdentifier (name : List Char) : List Char := '"' :: escapeIdentifier name ++ ['"']

def decodeIdentifier : List Char → List Char
  | '"' :: '"' :: tail => '"' :: decodeIdentifier tail
  | '"' :: _ => []
  | c :: tail => c :: decodeIdentifier tail
  | [] => []

theorem quoted_identifier_round_trip (name : List Char) :
    decodeIdentifier (escapeIdentifier name ++ ['"']) = name := by
  induction name with
  | nil => rfl
  | cons c tail ih =>
    by_cases quote : c = '"'
    · subst c
      simp [escapeIdentifier, decodeIdentifier] at ih ⊢
      exact ih
    · simpa [escapeIdentifier, quote, decodeIdentifier] using congrArg (List.cons c) ih

theorem quoteIdentifier_injective (a b : List Char) (same : quoteIdentifier a = quoteIdentifier b) : a = b := by
  have bodies : escapeIdentifier a ++ ['"'] = escapeIdentifier b ++ ['"'] := by
    simpa [quoteIdentifier] using same
  simpa only [quoted_identifier_round_trip] using congrArg decodeIdentifier bodies

theorem dotted_and_quoted_identifier_examples :
    quoteIdentifier "my.schema".toList = "\"my.schema\"".toList ∧
    quoteIdentifier "a\"b".toList = "\"a\"\"b\"".toList := by decide

end DuckDB

namespace Spark

def totalActive : List Nat → Nat := List.sum

theorem invocation_limit_bounds_total (perInvocation : Nat) (requests : List Nat)
    (bounded : ∀ count ∈ requests, count ≤ perInvocation) :
    totalActive requests ≤ requests.length * perInvocation := by
  induction requests with
  | nil => simp [totalActive]
  | cons count rest ih =>
    have head := bounded count (by simp)
    have tail := ih (fun count inside => bounded count (by simp [inside]))
    simp only [totalActive, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul] at *
    omega

/-- The same UDF can be invoked more than once. The cache is selected by invocation here. -/
def store {Key Value : Type} [DecidableEq Key] (cache : Nat → Key → Option Value)
    (invocation : Nat) (key : Key) (value : Value) : Nat → Key → Option Value :=
  fun scope input => if scope = invocation ∧ input = key then some value else cache scope input

theorem same_invocation_reuses_cache_entry {Key Value : Type} [DecidableEq Key]
    (cache : Nat → Key → Option Value) (invocation : Nat) (key : Key) (value : Value) :
    store cache invocation key value invocation key = some value := by simp [store]

theorem another_invocation_does_not_observe_entry {Key Value : Type} [DecidableEq Key]
    (cache : Nat → Key → Option Value) (invocation scope : Nat) (key : Key) (value : Value)
    (independent : scope ≠ invocation) :
    store cache invocation key value scope key = cache scope key := by simp [store, independent]

inductive Provider where
  | openai
  | azureKey
  | azureEntra
  deriving DecidableEq

inductive Credential where
  | openaiKey
  | azureUrl
  | azureKey
  deriving DecidableEq

def routeCredentials (route : Provider) : Credential → Bool :=
  match route with
  | .openai => fun credential => decide (credential = .openaiKey)
  | .azureKey => fun credential => decide (credential ≠ .openaiKey)
  | .azureEntra => fun credential => decide (credential = .azureUrl)

def workerOverride (route : Provider) (_inherited : Credential → Bool) : Credential → Bool :=
  routeCredentials route

theorem worker_provider_switch_masks_inherited_credentials (inherited : Credential → Bool) :
    workerOverride .openai inherited .azureUrl = false ∧
    workerOverride .openai inherited .azureKey = false ∧
    workerOverride .azureKey inherited .openaiKey = false ∧
    workerOverride .azureEntra inherited .openaiKey = false ∧
    workerOverride .azureEntra inherited .azureKey = false := ⟨rfl, rfl, rfl, rfl, rfl⟩

inductive ClientOwnership where
  | fabricPartition
  | configured
  deriving DecidableEq

def shouldClose (ownership : ClientOwnership) (resolved : Bool) : Bool :=
  match ownership with
  | .fabricPartition => resolved
  | .configured => false

theorem closes_only_resolved_partition_client (ownership : ClientOwnership) (resolved : Bool) :
    shouldClose ownership resolved = true ↔ ownership = .fabricPartition ∧ resolved = true := by
  cases ownership <;> simp [shouldClose]

/-- Spark Arrow batches preserve the declared Struct fields even for absent responses. -/
def renderStructRow {Field Value : Type} (fields : List Field)
    (response : Option (Field → Option Value)) : List (Field × Option Value) :=
  fields.map fun field => (field, response.bind fun getField => getField field)

theorem structured_arrow_fields_are_fixed {Field Value : Type} (fields : List Field)
    (response : Option (Field → Option Value)) : (renderStructRow fields response).map Prod.fst = fields := by
  simp [renderStructRow, List.map_map, Function.comp_def]

theorem absent_structured_response_has_null_fields {Field Value : Type} (fields : List Field) :
    (renderStructRow fields (none : Option (Field → Option Value))).map Prod.snd =
      List.replicate fields.length none := by
  induction fields with
  | nil => rfl
  | cons field tail ih => simp [renderStructRow, List.replicate_succ] at ih ⊢; exact ih

/-- `cost` is the token count of the complete value and need not be additive across segments. -/
def packChunks {Chunk : Type} (append : Chunk → Chunk → Chunk) (cost : Chunk → Nat) (limit : Nat) :
    Option Chunk → List Chunk → Option (List Chunk)
  | current, [] => some current.toList
  | current, next :: rest =>
    if cost next ≤ limit then
      match current with
      | none => packChunks append cost limit (some next) rest
      | some held =>
        if cost (append held next) ≤ limit then
          packChunks append cost limit (some (append held next)) rest
        else
          (packChunks append cost limit (some next) rest).map (List.cons held)
    else none

theorem packed_chunks_are_token_bounded {Chunk : Type} (append : Chunk → Chunk → Chunk)
    (cost : Chunk → Nat) (limit : Nat) (current : Option Chunk) (segments output : List Chunk)
    (holds : ∀ held ∈ current.toList, cost held ≤ limit)
    (packed : packChunks append cost limit current segments = some output) :
    ∀ chunk ∈ output, cost chunk ≤ limit := by
  induction segments generalizing current output with
  | nil =>
    have same : current.toList = output := by simpa [packChunks] using packed
    exact same ▸ holds
  | cons next rest ih =>
    by_cases nextFits : cost next ≤ limit
    · have nextBound : ∀ chunk ∈ (some next).toList, cost chunk ≤ limit := by simpa
      cases current with
      | none =>
        exact ih _ _ nextBound (by simpa [packChunks, nextFits] using packed)
      | some held =>
        by_cases joinedFits : cost (append held next) ≤ limit
        · have joinedBound : ∀ chunk ∈ (some (append held next)).toList, cost chunk ≤ limit := by simpa
          exact ih _ _ joinedBound (by simpa [packChunks, nextFits, joinedFits] using packed)
        · obtain ⟨tail, packedTail, same⟩ : ∃ tail, packChunks append cost limit (some next) rest = some tail ∧
              held :: tail = output := by
            simpa [packChunks, nextFits, joinedFits, Option.map_eq_some_iff] using packed
          subst output
          intro chunk inside
          rcases List.mem_cons.mp inside with same | inTail
          · subst chunk
            exact holds held (by simp)
          · exact ih _ _ nextBound packedTail chunk inTail
    · simp [packChunks, nextFits] at packed

end Spark

inductive OptionalSpelling where
  | typingOptional
  | pep604
  deriving DecidableEq

inductive Scalar where
  | text | integer | decimal | floating | boolean | binary | timestamp | date | time | uuid | dictionary | literal
  deriving DecidableEq

abbrev Spark.SignedLong (n : Int) : Prop := -(2 ^ 63 : Int) ≤ n ∧ n < 2 ^ 63

inductive SparkLiteral where
  | text (value : String)
  | integer (value : Int)
  | boolean (value : Bool)
  | unsupported

def SparkLiteral.scalar : SparkLiteral → Option Scalar
  | .text _ => some .text
  | .integer n => if Spark.SignedLong n then some .integer else none
  | .boolean _ => some .boolean
  | .unsupported => none

/-- `none` is an explicit null choice. It does not contribute a type. -/
def sparkLiteralScalar (values : List (Option SparkLiteral)) : Option Scalar :=
  match values.filterMap id with
  | [] => none
  | first :: rest =>
    match first.scalar with
    | none => none
    | some kind =>
      if rest.all (fun value => decide (value.scalar = some kind)) then some kind else none

theorem spark_literal_scalar_iff (values : List (Option SparkLiteral)) (kind : Scalar) :
    sparkLiteralScalar values = some kind ↔
      values.filterMap id ≠ [] ∧ ∀ value ∈ values.filterMap id, value.scalar = some kind := by
  unfold sparkLiteralScalar
  generalize values.filterMap id = nonNull
  cases nonNull with
  | nil => simp
  | cons first rest =>
    simp only [List.forall_mem_cons]
    cases first.scalar with
    | none => simp
    | some found =>
      by_cases same : found = kind
      · subst found
        simp [List.all_eq_true]
      · simp [same]

mutual
  inductive Annotation where
    | scalar (value : Scalar)
    | sparkLiteral (values : List (Option SparkLiteral))
    | array (element : Annotation)
    | optional (surface : OptionalSpelling) (element : Annotation)
    | union (first second : Annotation)
    | record (fields : Fields)

  inductive Fields where
    | empty
    | field (name : String) (annotation : Annotation) (rest : Fields)
end

inductive SqlType where
  | atom (name : String)
  | array (element : SqlType)
  | record (fields : List (String × SqlType))

inductive Engine where
  | duckdb
  | spark
  deriving DecidableEq

def scalarType : Engine → Scalar → Option SqlType
  | .duckdb, .text | .duckdb, .literal => some (.atom "VARCHAR")
  | .duckdb, .integer => some (.atom "BIGINT")
  | .duckdb, .floating => some (.atom "DOUBLE")
  | .duckdb, .boolean => some (.atom "BOOLEAN")
  | .duckdb, .binary => some (.atom "BLOB")
  | .duckdb, .timestamp => some (.atom "TIMESTAMP")
  | .duckdb, .date => some (.atom "DATE")
  | .duckdb, .time => some (.atom "TIME")
  | .duckdb, .decimal => some (.atom "DECIMAL(38,18)")
  | .duckdb, .uuid => some (.atom "UUID")
  | .duckdb, .dictionary => some (.atom "JSON")
  | .spark, .text => some (.atom "StringType")
  | .spark, .integer => some (.atom "LongType")
  | .spark, .floating => some (.atom "DoubleType")
  | .spark, .boolean => some (.atom "BooleanType")
  | .spark, _ => none

theorem duckdb_default_structured_types :
    scalarType .duckdb .integer = some (.atom "BIGINT") ∧
      scalarType .duckdb .decimal = some (.atom "DECIMAL(38,18)") ∧
      scalarType .duckdb .uuid = some (.atom "UUID") := ⟨rfl, rfl, rfl⟩

def duckdbStructuredTypeCases : Lean.Json :=
  let fields := [("signed_id", Scalar.integer), ("amount", Scalar.decimal), ("identifier", Scalar.uuid)]
  let types := fields.map fun (name, scalar) =>
    (name, match scalarType .duckdb scalar with
      | some (.atom kind) => Lean.toJson kind
      | _ => Lean.Json.null)
  Lean.Json.arr #[Lean.Json.mkObj [
    ("id", Lean.toJson "default-scalar-types"),
    ("types", Lean.Json.mkObj types)]]

mutual
  def sqlType (engine : Engine) : Annotation → Option SqlType
    | .scalar value => scalarType engine value
    | .sparkLiteral values =>
      if engine = .spark then (sparkLiteralScalar values).bind (scalarType .spark) else none
    | .array element => (sqlType engine element).map SqlType.array
    | .optional _ element => sqlType engine element
    | .union _ _ => none
    | .record fields => (sqlFields engine fields).map SqlType.record

  def sqlFields (engine : Engine) : Fields → Option (List (String × SqlType))
    | .empty => some []
    | .field name annotation rest => do
      let mapped ← sqlType engine annotation
      let rest ← sqlFields engine rest
      return (name, mapped) :: rest
end

def fieldNames : Fields → List String
  | .empty => []
  | .field name _ rest => name :: fieldNames rest

theorem mapped_struct_fields_preserve_order (engine : Engine) (fields : Fields)
    (result : List (String × SqlType)) (mapped : sqlFields engine fields = some result) :
    result.map Prod.fst = fieldNames fields := by
  induction fields using Fields.rec (motive_1 := fun _ => True) generalizing result with
  | scalar | sparkLiteral | array | optional | union | record => trivial
  | empty => simp [sqlFields] at mapped; simp [← mapped, fieldNames]
  | field name annotation rest _ ih =>
    cases headResult : sqlType engine annotation with
    | none => simp [sqlFields, headResult] at mapped
    | some kind =>
      cases tailResult : sqlFields engine rest with
      | none => simp [sqlFields, headResult, tailResult] at mapped
      | some tail =>
        simp [sqlFields, headResult, tailResult] at mapped
        simp [← mapped, fieldNames, ih tail tailResult]

theorem optional_spellings_map_identically (engine : Engine) (annotation : Annotation) :
    sqlType engine (.optional .typingOptional annotation) = sqlType engine (.optional .pep604 annotation) := rfl

theorem optional_array_elements_preserve_sql_element_type (engine : Engine) (annotation : Annotation) :
    sqlType engine (.array (.optional .pep604 annotation)) = sqlType engine (.array annotation) := rfl

theorem spark_literal_array_schema (values : List (Option SparkLiteral)) :
    sqlType .spark (.optional .pep604 (.array (.sparkLiteral values))) =
      ((sparkLiteralScalar values).bind (scalarType .spark)).map SqlType.array := rfl

theorem nonoptional_union_rejected_under_optional_or_array (engine : Engine) (a b : Annotation) :
    sqlType engine (.optional .typingOptional (.union a b)) = none ∧
      sqlType engine (.array (.union a b)) = none := ⟨rfl, rfl⟩

private def literalChoiceJson : Option SparkLiteral → Lean.Json
  | none => .null
  | some (.text text) => Lean.toJson text
  | some (.integer n) => Lean.toJson n
  | some (.boolean flag) => Lean.toJson flag
  | some .unsupported => Lean.Json.mkObj [("bytes", Lean.toJson "bytes")]

private def sparkLiteralCase (name : String) (values : List (Option SparkLiteral)) : Lean.Json :=
  let annotation : Annotation := .optional .pep604 (.array (.sparkLiteral values))
  let expected := match sqlType .spark annotation with
      | some (.array (.atom kind)) => Lean.toJson kind
      | _ => .null
  Lean.Json.mkObj [
      ("id", Lean.toJson name),
      ("choices", Lean.toJson (values.map literalChoiceJson)),
      ("expected", expected)]

def sparkLiteralCases : Lean.Json := Lean.toJson [
  sparkLiteralCase "spark-literal-integer"
      [some (.integer 0), some (.integer 1), some (.integer (-(2 ^ 63))), some (.integer (2 ^ 63 - 1)), none],
  sparkLiteralCase "spark-literal-boolean" [some (.boolean false), some (.boolean true), none],
  sparkLiteralCase "spark-literal-string" [some (.text "no"), some (.text "ok")],
  sparkLiteralCase "spark-literal-mixed" [some (.boolean false), some (.integer 0)],
  sparkLiteralCase "spark-literal-unsupported" [some .unsupported],
  sparkLiteralCase "spark-literal-null-only" [none],
  sparkLiteralCase "spark-literal-below-minimum" [some (.integer (-(2 ^ 63) - 1))],
  sparkLiteralCase "spark-literal-above-maximum" [some (.integer (2 ^ 63))]]

inductive ParseRequest where
  | explicitText
  | explicitStruct (fields : List String)
  | infer (hasTable hasField : Bool)
  deriving DecidableEq

inductive ParsePlan where
  | text
  | structure (fields : List String)
  | runInference
  deriving DecidableEq

def parsePlan : ParseRequest → Option ParsePlan
  | .explicitText => some .text
  | .explicitStruct fields => some (.structure fields)
  | .infer true true => some .runInference
  | .infer _ _ => none

theorem parse_runs_inference_only_for_complete_implicit_request (request : ParseRequest) :
    parsePlan request = some .runInference ↔ request = .infer true true := by
  cases request with
  | explicitText => simp [parsePlan]
  | explicitStruct fields => simp [parsePlan]
  | infer table field => cases table <;> cases field <;> simp [parsePlan]

/-- Cases exercise the public Python adapters in CI, with provider results supplied locally. -/
def conformanceJson : Lean.Json :=
  let rows : Rows Nat (Option String) := [(7, none), (7, some "keep"), (7, none), (7, none)]
  let fillPredictions : List (Option String) := [some "first", none, some "last"]
  let inputs : List (Option String) := [some "second", none, some "missing", some "first", some "second"]
  let respond := fun input => if input = "missing" then none else some (input ++ " result")
  let expected := DuckDB.scatter inputs ((inputs.filterMap id).map respond)
  let pieces := ["hello", "son"]
  let tokenCount := fun chunk => if chunk = "helloson" then 3 else 1
  let packed := Spark.packChunks String.append tokenCount 2 none pieces
  Lean.Json.mkObj [
    ("pandas", Lean.Json.mkObj [
      ("index", Lean.toJson (rows.map Prod.fst)),
      ("values", Lean.toJson (rows.map Prod.snd)),
      ("predictions", Lean.toJson fillPredictions),
      ("expected", Lean.toJson ((Pandas.fill rows fillPredictions).map Prod.snd))]),
    ("duckdb", Lean.Json.mkObj [
      ("inputs", Lean.toJson inputs),
      ("expected", Lean.toJson expected)]),
    ("chunks", Lean.Json.mkObj [
      ("input", Lean.toJson (String.intercalate " " pieces)),
      ("max_tokens", Lean.toJson (2 : Nat)),
      ("expected", Lean.toJson packed)])]

end OpenAIVec.Integrations
