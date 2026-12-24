import Lean
import Required
import OpenAIVec.Rows
import OpenAIVec.Similarity
import OpenAIVec.NumericResults
import OpenAIVec.ResponseContracts
import OpenAIVec.TypedKeys
import OpenAIVec.FileIdentity
import OpenAIVec.SparkSchema
import OpenAIVec.Drain
import OpenAIVec.Admission
import OpenAIVec.Ownership
import OpenAIVec.Payload
import OpenAIVec.Alignment
import OpenAIVec.RetryBudget
import OpenAIVec.Uploads
import OpenAIVec.Bounds
import OpenAIVec.Provider
import OpenAIVec.Adaptive
import OpenAIVec.Checkpoint
import OpenAIVec.Execution
import OpenAIVec.Integrations
import OpenAIVec.Polars
import OpenAIVec.SchemaTasks
import OpenAIVec.Workflow

open Lean Elab Command System

private partial def modelModules (dir : FilePath) (parent : Name) : IO (Array Name) := do
  let mut modules := #[]
  for entry in ← dir.readDir do
    if ← entry.path.isDir then
      modules := modules ++ (← modelModules entry.path (.str parent entry.fileName))
    else if entry.path.extension == some "lean" then
      if let some stem := entry.path.fileStem then
        modules := modules.push (.str parent stem)
  return modules

open OpenAIVec.Rows in
private def checkRows : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Rows
  return #[
    ← pin `OpenAIVec.Rows.isolated_read
      (← `(∀ (s : Store) (i : Nat) (frame : Frame) (steps : List Action),
        s i = none → (∀ a ∈ steps, a.owner ≠ i) →
        read (run (step s (.bind i frame)) steps) i = some frame)),
    ← pin `OpenAIVec.Rows.release_preserves_others
      (← `(∀ (s : Store) (i j : Nat), j ≠ i → read (step s (.release i)) j = read s j)),
    ← pin `OpenAIVec.Rows.encode_preserves_columns
      (← `(∀ fields : Fields, encode fields = fields))
  ]

open OpenAIVec.Similarity in
private def checkSimilarity : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Similarity
  return #[
    ← pin `OpenAIVec.Similarity.candidate_provenance
      (← `(∀ {Query Target : Type} (k : Nat) (queries : List Query)
        (targets : List Target) (score : Query → Target → Int) (id : Nat) (query : Query)
        (rows : List (Target × Int)) (target : Target) (value : Int),
        (id, query, rows) ∈ rank k queries targets score → (target, value) ∈ rows →
        query ∈ queries ∧ target ∈ targets ∧ value = score query target))
  ]

open OpenAIVec.TypedKeys in
private def checkTypedKeys : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.TypedKeys
  return #[
    ← pin `OpenAIVec.TypedKeys.work_membership
      (← `(∀ {Key Identity : Type} [DecidableEq Identity] (encode : Key → Identity),
        Function.Injective encode → ∀ (blocked inputs : List Key) (key : Key),
        encode key ∈ plan encode blocked inputs ↔ key ∈ inputs ∧ key ∉ blocked)),
    ← pin `OpenAIVec.TypedKeys.restore_alignment
      (← `(∀ {Key Identity Value : Type} (encode : Key → Identity) (lookup : Identity → Value)
        (inputs : List Key) (index : Nat),
        (restore encode lookup inputs)[index]? = inputs[index]?.map (fun key => lookup (encode key))))
  ]

open OpenAIVec.FileIdentity in
private def checkFileIdentity : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.FileIdentity
  return #[
    ← pin `OpenAIVec.FileIdentity.resolve_preserves_identity
      (← `(∀ (key : Identity) (observed : Option String) (published : Identity),
        resolve key observed = some published → published = key)),
    ← pin `OpenAIVec.FileIdentity.file_requires_matching_version
      (← `(∀ (path version : String) (observed : Option String),
        resolve (.file path version) observed = some (.file path version) ↔ observed = some version))
  ]

open OpenAIVec.SparkSchema in
private def checkSparkSchema : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.SparkSchema
  return #[
    ← pin `OpenAIVec.SparkSchema.acceptance_preserved
      (← `(∀ input : Sentiment, workerAccepts input = true ↔ valid input)),
    ← pin `OpenAIVec.SparkSchema.columns_preserved
      (← `(∀ (codes : List String) (output : Option (String → String)),
        (render codes output).map Prod.fst = codes.map OpenAIVec.SchemaTasks.pythonTranslationAttribute))
  ]

open OpenAIVec.Drain in
private def checkDrain : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Drain
  return #[
    ← pin `OpenAIVec.Drain.leave_preserves_tasks
      (← `(∀ (limit : Nat) (s : Pool), (step limit s .leave).calls.sum = s.calls.sum)),
    ← pin `OpenAIVec.Drain.active_preserves_keys
      (← `(∀ (limit : Nat) (s : Pool),
        (step limit s .leave).calls ≠ [] → (step limit s .leave).keys = s.keys)),
    ← pin `OpenAIVec.Drain.quiescent_bound
      (← `(∀ (limit : Nat) (trace : List Action), (run limit trace).calls = [] →
        (run limit trace).calls.sum = 0 ∧ (run limit trace).keys.length ≤ limit))
  ]

open OpenAIVec.Admission in
private def checkAdmission : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Admission
  return #[
    ← pin `OpenAIVec.Admission.reachable_bound
      (← `(∀ (limit : Nat) (events : List Event), (run limit events).total ≤ limit)),
    ← pin `OpenAIVec.Admission.release_frees_slot
      (← `(∀ (limit : Nat) (s : OpenAIVec.Admission.State) (kind : Kind) (outcome : Outcome),
        0 < s.count kind → (step limit s (.release kind outcome)).total + 1 = s.total))
  ]

open OpenAIVec.Ownership in
private def checkOwnership : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Ownership
  return #[
    ← pin `OpenAIVec.Ownership.reachable_safe
      (← `(∀ trace : List Action, Safe (run trace))),
    ← pin `OpenAIVec.Ownership.rescue_after_failure
      (← `(∀ (s : Slot) (token : Nat) (result : Outcome), s.owners = [token] → result ≠ .success →
        token ∈ (step s (.finish token result)).notified ∧
        (step (step s (.finish token result)) .acquire).owners = [s.next])),
    ← pin `OpenAIVec.Ownership.stale_preserves_slot
      (← `(∀ (s : Slot) (token : Nat) (result : Outcome),
        token ∉ s.owners → step s (.finish token result) = s)),
    ← pin `OpenAIVec.Ownership.wait_does_not_hold_claims
      (← `(∀ (keys : List Nat) (slots : Nat → Slot) (key : Nat), recovery keys slots = .wait key →
        ∀ k ∈ keys, (step (slots k) .acquire).next = (slots k).next))
  ]

open OpenAIVec.Payload in
private def checkPayload : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Payload
  return #[
    ← pin `OpenAIVec.Payload.protected_preserved
      (← `(∀ (endpoint : Endpoint) (planned extra effective : Body), merge endpoint planned extra = some effective →
        ∀ key : String, key ∈ protectedFields endpoint → effective key = planned key)),
    ← pin `OpenAIVec.Payload.extension_preserved
      (← `(∀ (endpoint : Endpoint) (planned extra effective : Body), merge endpoint planned extra = some effective →
        ∀ key value : String, extra key = some value → effective key = some value))
  ]

open OpenAIVec.Alignment in
private def checkAlignment : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Alignment
  return #[
    ← pin `OpenAIVec.Alignment.key_and_value_at
      (← `(∀ (r : Request) (i : Nat),
        (align r)[i]? = r.sent[i]?.map (fun p => (p.1, (r.parsed.getD []).lookup p.2)))),
    ← pin `OpenAIVec.Alignment.rejected_chunk_preserves_earlier
      (← `(∀ (old : Entries) (requests : List Request) (r : Request), r ∈ requests → accepts r = false →
        commit old requests = old)),
    ← pin `OpenAIVec.Alignment.accepted_keys
      (← `(∀ (old : Entries) (requests : List Request), requests.all accepts = true →
        (commit old requests).map Prod.fst = old.map Prod.fst ++ (requests.flatMap Request.sent).map Prod.fst))
  ]

open OpenAIVec.RetryBudget in
private def checkRetryBudget : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.RetryBudget
  return #[
    ← pin `OpenAIVec.RetryBudget.attempt_bound
      (← `(∀ (p : Policy) (trace : List Event),
        (run p trace).attempts ≤ p.maxAttempts * (p.maxValidationRetries + 1))),
    ← pin `OpenAIVec.RetryBudget.starts_before_deadline
      (← `(∀ (p : Policy) (trace : List Event) (deadline : Nat), p.deadline = some deadline →
        ∀ t ∈ (run p trace).starts, t < deadline)),
    ← pin `OpenAIVec.RetryBudget.terminal_stops
      (← `(∀ (p : Policy) (s : Budget) (e : Event), s.result ≠ none → step p s e = s)),
    ← pin `OpenAIVec.RetryBudget.elapsed_accounting
      (← `(∀ (p : Policy) (s : Budget) (e : Event), (step p s e).elapsed =
        s.elapsed + (if s.attempts < (step p s e).attempts then e.duration else 0) +
        ((step p s e).waits.sum - s.waits.sum)))
  ]

open OpenAIVec.Uploads in
private def checkUploads : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Uploads
  return #[
    ← pin `OpenAIVec.Uploads.issued_file_gets_one_delete
      (← `(∀ (fileId : String) (result : Prediction) (failed : Bool),
        (run (some fileId) result failed).deletes = [fileId])),
    ← pin `OpenAIVec.Uploads.cleanup_failure_is_terminal
      (← `(∀ (fileId : String) (result : Prediction), (run (some fileId) result true).outcome = .deleteFailed ∧
        splittable (run (some fileId) result true).outcome = false)),
    ← pin `OpenAIVec.Uploads.only_prediction_size_may_split
      (← `(∀ (issued : Option String) (result : Prediction) (failed : Bool),
        splittable (run issued result failed).outcome = true ↔
        issued.isSome = true ∧ result = .sizeError ∧ failed = false))
  ]

open OpenAIVec.Bounds in
private def checkBounds : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Bounds
  return #[
    ← pin `OpenAIVec.Bounds.check_exact
      (← `(∀ (lo hi : Option Int) (nullable : Bool) (x : Int), check lo hi nullable (some x) = true ↔
        OpenAIVec.SchemaTasks.Accepts (.integer lo hi) (.integer x))),
    ← pin `OpenAIVec.Bounds.reversed_rejected
      (← `(∀ lo hi : Int, hi < lo → ordered (some lo) (some hi) = false)),
    ← pin `OpenAIVec.Bounds.tight_interval
      (← `(∀ (n : Int) (nullable : Bool) (x : Int), check (some n) (some n) nullable (some x) = true ↔ x = n)),
    ← pin `OpenAIVec.Bounds.null_iff_nullable
      (← `(∀ (lo hi : Option Int) (nullable : Bool), check lo hi nullable none = nullable))
  ]

open OpenAIVec.Provider in
private def checkProvider : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Provider
  return #[
    ← pin `OpenAIVec.Provider.setup_routes
      (← `(∀ (s : OpenAIVec.Provider.State) (choice : Setup),
        driver (setup s choice) = .ok (expected choice s.ambient) ∧
        worker (setup s choice) = .ok (expected choice s.ambient))),
    ← pin `OpenAIVec.Provider.cleanup_owned
      (← `(∀ (s : OpenAIVec.Provider.State) (choice : Setup) (used : Bool),
        cleanup (setup s choice) used = true ↔ choice = .fabric ∧ used = true))
  ]

open OpenAIVec.Adaptive in
private def checkAdaptive : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Adaptive
  return #[
    ← pin `OpenAIVec.Adaptive.mismatch_excluded
      (← `(∀ (target minimum count returned ticks : Nat),
        count ≠ returned → measured target minimum count returned ticks = target)),
    ← pin `OpenAIVec.Adaptive.reduction_bounds
      (← `(∀ (target minimum failed : Nat), 0 < minimum → minimum ≤ target →
        minimum ≤ reduced target minimum failed ∧ reduced target minimum failed ≤ target)),
    ← pin `OpenAIVec.Adaptive.first_touch_retention
      (← `(∀ (a b : Nat), a ≠ b → retain 1 [] [a, b, a] = [b])),
    ← pin `OpenAIVec.Adaptive.split_call_bound
      (← `(∀ (provider depth count : Nat), 0 < count → (splitTrace provider depth count).1.length ≤ 2 * count - 1)),
    ← pin `OpenAIVec.Adaptive.target_stays_positive
      (← `(∀ (minimum target : Nat) (trace : List Observation),
        0 < minimum → minimum ≤ target → 0 < trace.foldl (update minimum) target))
  ]

open OpenAIVec.Checkpoint in
private def checkCheckpoint : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Checkpoint
  return #[
    ← pin `OpenAIVec.Checkpoint.committed_id_not_repeated
      (← `(∀ (work : List Nat) (rows : List (Nat × Option String)) (id : Nat) (value : Option String),
        (id, value) ∈ rows → id ∉ remaining work rows)),
    ← pin `OpenAIVec.Checkpoint.recovered_progress
      (← `(∀ (rows batch : List (Nat × Option String)) (cut : Cut),
        (progress (recover rows batch cut)).completed =
        rows.length + (if cut = .beforeInsert then 0 else batch.length))),
    ← pin `OpenAIVec.Checkpoint.publication_complete
      (← `(∀ (work : List (Nat × String)) (rows source output : Rows), finish work rows source = some output →
        (∀ id ∈ work.map Prod.fst, id ∈ rows.map Prod.fst) ∧ output.map Prod.fst = source.map Prod.fst)),
    ← pin `OpenAIVec.Checkpoint.resumed_work_complete
      (← `(∀ (work : List Nat) (rows : Rows) (result : Nat → Option String),
        remaining work (rows ++ (remaining work rows).map fun id => (id, result id)) = []))
  ]

open OpenAIVec.Integrations in
private def checkDuckDBStructuredTypes : CommandElabM Name := do
  Required.checkTheorem `OpenAIVec.Integrations `OpenAIVec.Integrations.duckdb_default_structured_types
    (← `(scalarType .duckdb .integer = some (.atom "BIGINT") ∧
      scalarType .duckdb .decimal = some (.atom "DECIMAL(38,18)") ∧
      scalarType .duckdb .uuid = some (.atom "UUID")))

open OpenAIVec.Integrations.EmbeddingColumns in
private def checkEmbeddingColumns : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Integrations
  return #[
    ← pin `OpenAIVec.Integrations.EmbeddingColumns.read_packFrom
      (← `(∀ {Value : Type} (rows : List (Option (List Value))) (start : Nat),
        let layout := packFrom start rows
        readFrom start layout.values layout.ends layout.valid = rows)),
    ← pin `OpenAIVec.Integrations.EmbeddingColumns.row_ends_in_buffer
      (← `(∀ {Value : Type} (rows : List (Option (List Value))) (start : Nat),
        ∀ offset ∈ (packFrom start rows).ends,
          start ≤ offset ∧ offset ≤ start + (packFrom start rows).values.length))
  ]

open OpenAIVec.Integrations in
private def checkSparkLiterals : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Integrations
  return #[
    ← pin `OpenAIVec.Integrations.spark_literal_scalar_iff
      (← `(∀ (values : List (Option SparkLiteral)) (kind : Scalar),
        sparkLiteralScalar values = some kind ↔
          values.filterMap id ≠ [] ∧ ∀ value ∈ values.filterMap id, value.scalar = some kind)),
    ← pin `OpenAIVec.Integrations.spark_literal_array_schema
      (← `(∀ (values : List (Option SparkLiteral)),
        sqlType .spark (.optional .pep604 (.array (.sparkLiteral values))) =
          ((sparkLiteralScalar values).bind (scalarType .spark)).map SqlType.array))
  ]

open OpenAIVec.NumericResults OpenAIVec.Integrations in
private def checkNumericResults : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.NumericResults
  return #[
    ← pin `OpenAIVec.NumericResults.Cosine.compatible_iff_rectangular
      (← `(∀ (left right : Cosine.Rows),
        Cosine.compatible left right = true ↔ Cosine.RectangularPair left right)),
    ← pin `OpenAIVec.NumericResults.Cosine.evaluate_preserves_count
      (← `(∀ (left right : Cosine.Rows) (scores : List (Option (Int × Int × Int))),
        Cosine.evaluate left right = some scores → scores.length = left.length)),
    ← pin `OpenAIVec.NumericResults.Cosine.zero_vector_has_no_score
      (← `(∀ (count : Nat) (row : List Int),
        Cosine.moments (List.replicate count 0) row = none ∧
        Cosine.moments row (List.replicate count 0) = none)),
    ← pin `OpenAIVec.NumericResults.Spark.long_value_exact
      (← `(∀ (path : String) (input output : Int),
        Spark.longValue path (some input) = Except.ok (some output) ↔
          (-(2 ^ 63 : Int) ≤ input ∧ input < 2 ^ 63) ∧ output = input)),
    ← pin `OpenAIVec.NumericResults.Spark.long_value_rejects_outside
      (← `(∀ (path : String) (input : Int),
        Spark.longValue path (some input) = Except.error path ↔
          ¬ (-(2 ^ 63 : Int) ≤ input ∧ input < 2 ^ 63))),
    ← pin `OpenAIVec.NumericResults.Spark.missing_long_stays_null
      (← `(∀ path : String, Spark.longValue path none = Except.ok none)),
    ← pin `OpenAIVec.NumericResults.Spark.numeric_types_under_optional_and_array
      (← `(sqlType .spark (.optional .pep604 (.scalar .integer)) = some (.atom "LongType") ∧
        sqlType .spark (.array (.optional .pep604 (.scalar .floating))) =
          some (.array (.atom "DoubleType")))),
    ← pin `OpenAIVec.NumericResults.Embeddings.edit_preserves_other_result
      (← `(∀ (batch : Embeddings.Batch) (selected other : Nat) (value : Embeddings.Vector),
        selected ≠ other → (Embeddings.edit batch selected value).rows[other]? = batch.rows[other]?)),
    ← pin `OpenAIVec.NumericResults.Embeddings.read_after_edit_is_cache_hit
      (← `(∀ (provider : String → Embeddings.Vector) (cached keys later : List String)
        (index : Nat) (replacement : Embeddings.Vector),
        (∀ key ∈ later, key ∈ keys) →
        let after := Embeddings.read provider
          (Embeddings.edit (Embeddings.read provider cached keys) index replacement).cached later
        after.requests = [] ∧ after.rows = later.map provider))
  ]

open OpenAIVec.ResponseContracts in
private def checkResponseContracts : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.ResponseContracts
  return #[
    ← pin `OpenAIVec.ResponseContracts.work_membership
      (← `(∀ (scope : OpenAIVec.ResponseContracts.Scope) (blocked : List Key) (inputs : List String) (input : String),
        (scope, input) ∈ work scope blocked inputs ↔ input ∈ inputs ∧ (scope, input) ∉ blocked)),
    ← pin `OpenAIVec.ResponseContracts.result_at_position
      (← `(∀ (scope : OpenAIVec.ResponseContracts.Scope) (entries : Entries) (inputs : List String) (i : Nat),
        (results scope entries inputs)[i]? =
          inputs[i]?.map (fun input => entries.lookup (scope, input)))),
    ← pin `OpenAIVec.ResponseContracts.writing_isolated
      (← `(∀ (scope other : OpenAIVec.ResponseContracts.Scope) (entries : Entries) (input : String)
        (value : Option String),
        other ≠ scope →
          results other (((scope, input), value) :: entries) [input] = results other entries [input])),
    ← pin `OpenAIVec.ResponseContracts.restore_iff
      (← `(∀ (rebuilt : String) (valid : String → Bool) (record : Record),
        restore rebuilt valid record = some record.value ↔
          record.version = 1 ∧ record.schema = rebuilt ∧ valid record.value = true)),
    ← pin `OpenAIVec.ResponseContracts.admits_iff
      (← `(∀ (budget : Budget) (items envelope instructions schema : Nat),
        admits budget items envelope instructions schema = true ↔
          0 < items ∧ items ≤ budget.maxItems ∧
          envelope + instructions + schema + 32 + budget.feedbackReserve +
            max budget.outputCap (budget.expectedPerItem * items) ≤ budget.maxTokens)),
    ← pin `OpenAIVec.ResponseContracts.correction_replaces_reserve
      (← `(∀ (budget : Budget) (items envelope amended schema : Nat),
        estimate { budget with feedbackReserve := 0 } items envelope amended schema =
          envelope + amended + schema + 32 + max budget.outputCap (budget.expectedPerItem * items)))
  ]

open OpenAIVec.Polars in
private def checkPolars : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Polars
  return #[
    ← pin `OpenAIVec.Polars.rejects_local_before_collect
      (← `(∀ (request : Request) (source : Option Frame) (core : List String → CoreReply)
        (convert : Json → Except Failure Json) (error : Failure), localError request = some error →
        run request source core convert = ⟨0, [], .error error⟩)),
    ← pin `OpenAIVec.Polars.lazy_collects_once
      (← `(∀ (request : Request) (source : Option Frame) (core : List String → CoreReply)
        (convert : Json → Except Failure Json), request.deferred = true → localError request = none →
        (run request source core convert).collects = 1)),
    ← pin `OpenAIVec.Polars.rejected_preprocessing_sends_nothing
      (← `(∀ (request : Request) (source : Option Frame) (core : List String → CoreReply)
        (convert : Json → Except Failure Json) (collects : Nat) (error : Failure),
        prepare request source = (collects, .error error) →
        run request source core convert = ⟨collects, [], .error error⟩)),
    ← pin `OpenAIVec.Polars.exact_column_checks
      (← `(∀ (request : Request) (frame : Frame), checkColumns request frame = .ok frame ↔
        request.column ∈ frame.columns ∧ request.output ∉ frame.columns ∧
        (frame.dtype = .string ∨ frame.dtype = .null))),
    ← pin `OpenAIVec.Polars.exact_scatter_at_position
      (← `(∀ (rows : List Row) (lookup : String → Option Json) (index : Nat),
        (scatter rows (OpenAIVec.Execution.restoreOrder lookup (present rows))).bind (·[index]?) =
        rows[index]?.map (fun row => (row, row.2.bind lookup)))),
    ← pin `OpenAIVec.Polars.no_texts_skip_core
      (← `(∀ (request : Request) (source : Option Frame) (frame : Frame) (core : List String → CoreReply)
        (convert : Json → Except Failure Json) (collects : Nat),
        prepare request source = (collects, .ok frame) → present frame.rows = [] →
        run request source core convert =
          ⟨collects, [], .ok ⟨frame.columns ++ [request.output], frame.rows.map fun row => (row, none)⟩⟩)),
    ← pin `OpenAIVec.Polars.singleton_first_fresh
      (← `(∀ (seen : List String) (key : String) (rest : List String), key ∉ seen →
        singletonBatches seen (key :: rest) = [key] :: singletonBatches (key :: seen) rest)),
    ← pin `OpenAIVec.Polars.singleton_skips_seen
      (← `(∀ (seen : List String) (key : String) (rest : List String), key ∈ seen →
        singletonBatches seen (key :: rest) = singletonBatches seen rest)),
    ← pin `OpenAIVec.Polars.singleton_work_is_ordered_unique
      (← `(∀ inputs : List String, (singletonBatches [] inputs).flatten.Nodup ∧
        (singletonBatches [] inputs).flatten.Sublist inputs ∧
        ∀ key, key ∈ (singletonBatches [] inputs).flatten ↔ key ∈ inputs)),
    ← pin `OpenAIVec.Polars.count_mismatch_never_appends
      (← `(∀ (request : Request) (frame : Frame) (convert : Json → Except Failure Json)
        (values : List (Option Json)), values.length ≠ (present frame.rows).length →
        finish request frame convert values = .error .count)),
    ← pin `OpenAIVec.Polars.scatter_accepts_exact_count
      (← `(∀ (rows : List Row) (values : List (Option Json)),
        (scatter rows values).isSome = true ↔ values.length = (present rows).length)),
    ← pin `OpenAIVec.Polars.conversion_failure_never_appends
      (← `(∀ (request : Request) (frame : Frame) (convert : Json → Except Failure Json)
        (values : List (Option Json)) (error : Failure), values.length = (present frame.rows).length →
        values.mapM (fun value => value.mapM convert) = .error error →
        finish request frame convert values = .error error)),
    ← pin `OpenAIVec.Polars.no_partial_result_on_core_error
      (← `(∀ (request : Request) (source : Option Frame) (frame : Frame) (core : List String → CoreReply)
        (convert : Json → Except Failure Json) (collects : Nat),
        prepare request source = (collects, .ok frame) → present frame.rows ≠ [] →
        ∀ error : Failure, (core (present frame.rows)).results = .error error →
        run request source core convert = ⟨collects, (core (present frame.rows)).sent, .error error⟩)),
    ← pin `OpenAIVec.Polars.append_retains_source
      (← `(∀ (request : Request) (frame : Frame) (convert : Json → Except Failure Json)
        (values : List (Option Json)) (output : Output), finish request frame convert values = .ok output →
        output.columns = frame.columns ++ [request.output] ∧ output.rows.map Prod.fst = frame.rows)),
    ← pin `OpenAIVec.Polars.namespace_collision_leaves_slots_unchanged
      (← `(∀ (slots : NamespaceSlots), (slots.dataFrame || slots.lazyFrame || slots.series) = true →
        register slots = (slots, some .namespaceTaken))),
    ← pin `OpenAIVec.Polars.free_namespaces_install_together
      (← `(∀ (strict : Bool), registerAccessors ⟨false, false, false⟩ ⟨false, false, false⟩ strict =
        ⟨⟨true, true, true⟩, ⟨true, true, true⟩, none, none⟩)),
    ← pin `OpenAIVec.Polars.sync_conflict_aborts_registration
      (← `(∀ (ai aio : NamespaceSlots) (strict : Bool), (ai.dataFrame || ai.lazyFrame || ai.series) = true →
        registerAccessors ai aio strict = ⟨ai, aio, some .namespaceTaken, none⟩)),
    ← pin `OpenAIVec.Polars.async_conflict_keeps_sync_registration
      (← `(∀ (aio : NamespaceSlots), (aio.dataFrame || aio.lazyFrame || aio.series) = true →
        registerAccessors ⟨false, false, false⟩ aio false = ⟨⟨true, true, true⟩, aio, none, some .namespaceTaken⟩)),
    ← pin `OpenAIVec.Polars.async_conflict_as_error_leaves_namespaces_unchanged
      (← `(∀ (aio : NamespaceSlots), (aio.dataFrame || aio.lazyFrame || aio.series) = true →
        registerAccessors ⟨false, false, false⟩ aio true =
          ⟨⟨false, false, false⟩, aio, some .warningAsError, none⟩)),
    ← pin `OpenAIVec.Polars.Async.reachable_bound
      (← `(∀ (limit : Nat) (rows : List Row) (events : List Async.Event),
        (Async.run limit rows events).running.length ≤ limit)),
    ← pin `OpenAIVec.Polars.Async.full_does_not_admit
      (← `(∀ (limit : Nat) (s : Async.Dispatch), limit ≤ s.running.length →
        Async.step limit s .admit = s)),
    ← pin `OpenAIVec.Polars.Async.issued_prefix_matches_deduplication
      (← `(∀ (limit : Nat) (rows : List Row) (events : List Async.Event),
        (Async.run limit rows events).sent ++ (Async.run limit rows events).queued =
          (singletonBatches [] (present rows)).flatten)),
    ← pin `OpenAIVec.Polars.Async.stopped_never_sends
      (← `(∀ (limit : Nat) (s : Async.Dispatch) (events : List Async.Event) (error : Failure),
        s.stopped = some error → (events.foldl (Async.step limit) s).sent = s.sent ∧
          (events.foldl (Async.step limit) s).stopped = some error)),
    ← pin `OpenAIVec.Polars.Async.publish_waits_for_drain
      (← `(∀ (request : Request) (frame : Frame) (s : Async.Dispatch), s.running ≠ [] →
        Async.publish request frame s = none)),
    ← pin `OpenAIVec.Polars.Async.drained_failure_never_publishes
      (← `(∀ (request : Request) (frame : Frame) (s : Async.Dispatch) (error : Failure),
        s.stopped = some error → s.running = [] → Async.publish request frame s = some (.error error))),
    ← pin `OpenAIVec.Polars.Async.publish_uses_row_keys
      (← `(∀ (request : Request) (frame : Frame) (s : Async.Dispatch) (lookup : String → Option Json),
        s.running = [] → s.queued = [] → s.stopped = none →
        (∀ key ∈ present frame.rows, List.lookup key s.completed = some (lookup key)) →
        Async.publish request frame s =
          some (.ok ⟨frame.columns ++ [request.output], frame.rows.map fun row => (row, row.2.bind lookup)⟩)))
  ]

-- Audit every model module and export verified theorem names for the documentation.
run_cmd do
  let env ← getEnv
  let modules := env.allImportedModuleNames
  let source := FilePath.mk (← getFileName)
  let dir := source.parent.getD "." / "OpenAIVec"
  for model in ← liftIO (modelModules dir `OpenAIVec) do
    unless modules.contains model do
      throwError "Import {model} into Verify.lean"

  let mut required ← Required.check
  required := required ++ (← checkRows)
  required := required ++ (← checkSimilarity)
  required := required ++ (← checkTypedKeys)
  required := required ++ (← checkFileIdentity)
  required := required ++ (← checkSparkSchema)
  required := required ++ (← checkDrain)
  required := required ++ (← checkAdmission)
  required := required ++ (← checkOwnership)
  required := required ++ (← checkPayload)
  required := required ++ (← checkAlignment)
  required := required ++ (← checkRetryBudget)
  required := required ++ (← checkUploads)
  required := required ++ (← checkBounds)
  required := required ++ (← checkProvider)
  required := required ++ (← checkAdaptive)
  required := required ++ (← checkCheckpoint)
  required := required.push (← checkDuckDBStructuredTypes)
  required := required ++ (← checkEmbeddingColumns)
  required := required ++ (← checkSparkLiterals)
  required := required ++ (← checkNumericResults)
  required := required ++ (← checkResponseContracts)
  required := required ++ (← checkPolars)
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut theorems : Array Json := #[]
  for (name, info) in env.constants.toList do
    if let some index := env.getModuleIdxFor? name then
      let moduleName := modules[index.toNat]!
      if Name.isPrefixOf `OpenAIVec moduleName then
        if let .axiomInfo _ := info then
          throwError "Unexpected axiom: {name}"
        if let .thmInfo _ := info then
          for dependency in ← Lean.collectAxioms name do
            unless allowed.contains dependency do
              throwError "Theorem {name} depends on unexpected axiom {dependency}"
          if !name.isInternal && !isPrivateName name then
            theorems := theorems.push (Json.mkObj [
              ("theorem", toJson name.toString),
              ("required", toJson (required.contains name)),
              ("module", toJson moduleName.toString)])
  unless theorems.size > 0 do
    throwError "No public proof declarations found"
  if let some path ← liftIO (IO.getEnv "OPENAIVEC_THEOREM_REPORT") then
    liftIO (IO.FS.writeFile path (Json.arr theorems).compress)
  for (envName, conformance) in [
      ("OPENAIVEC_CONTRACT_CASES", Json.mkObj ([
        ("ROWS", OpenAIVec.Rows.cases),
        ("SIMILARITY", OpenAIVec.Similarity.cases),
        ("KEYS", OpenAIVec.TypedKeys.cases),
        ("FILE", OpenAIVec.FileIdentity.cases),
        ("SPARK", OpenAIVec.SparkSchema.cases),
        ("DRAIN", OpenAIVec.Drain.cases),
        ("ASYNC", OpenAIVec.Admission.cases),
        ("OWNERS", OpenAIVec.Ownership.cases),
        ("PLAN", OpenAIVec.Payload.cases),
        ("ALIGN", OpenAIVec.Alignment.cases),
        ("RETRY", OpenAIVec.RetryBudget.cases),
        ("UPLOADS", OpenAIVec.Uploads.cases),
        ("BOUNDS", OpenAIVec.Bounds.cases),
        ("PROVIDER", OpenAIVec.Provider.cases),
        ("ADAPT", OpenAIVec.Adaptive.cases),
        ("CHECKPOINT", OpenAIVec.Checkpoint.cases),
        ("DUCKDB-STRUCT-001", OpenAIVec.Integrations.duckdbStructuredTypeCases),
        ("EMBED-COLUMN-001", OpenAIVec.Integrations.EmbeddingColumns.cases),
        ("COSINE", OpenAIVec.NumericResults.Cosine.cases),
        ("SPARK_NUMERIC", OpenAIVec.NumericResults.Spark.cases),
        ("SPARK_LITERAL", OpenAIVec.Integrations.sparkLiteralCases),
        ("EMBEDDING_RESULTS", OpenAIVec.NumericResults.Embeddings.cases),
        ("PARSE", OpenAIVec.ResponseContracts.parseCases),
        ("INFERRED-CACHE", OpenAIVec.ResponseContracts.recordCases),
        ("RESP-BUDGET", OpenAIVec.ResponseContracts.budgetCases)] ++ OpenAIVec.Polars.cases)),
      ("OPENAIVEC_TASK_CONFORMANCE", OpenAIVec.SchemaTasks.taskConformance),
      ("OPENAIVEC_EXECUTION_CONFORMANCE", OpenAIVec.Execution.conformanceJson),
      ("OPENAIVEC_INTEGRATIONS_CONFORMANCE", OpenAIVec.Integrations.conformanceJson)] do
    if let some path ← liftIO (IO.getEnv envName) then
      liftIO (IO.FS.writeFile path conformance.compress)
  logInfo m!"Audited {theorems.size} public theorems from OpenAIVec."
