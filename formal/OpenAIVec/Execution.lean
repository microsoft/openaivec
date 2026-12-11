import Lean

namespace OpenAIVec.Execution

section Cache
variable {Key Value : Type}

section Deduplication
variable [DecidableEq Key]

/-- Scan inputs in order, retaining the first occurrence of each unseen key. -/
def unseenKeys (seen : List Key) : List Key → List Key
  | [] => []
  | key :: rest =>
    if key ∈ seen then unseenKeys seen rest
    else key :: unseenKeys (key :: seen) rest

theorem unseenKeys_membership {seen inputs : List Key} {key : Key} :
    key ∈ unseenKeys seen inputs ↔ key ∈ inputs ∧ key ∉ seen := by
  induction inputs generalizing seen with
  | nil => simp [unseenKeys]
  | cons head tail ih =>
    by_cases h : head ∈ seen
    · rw [unseenKeys, ite_eq_left h, ih]
      simp only [List.mem_cons]
      constructor
      · exact fun ⟨hm, hn⟩ => ⟨Or.inr hm, hn⟩
      · rintro ⟨rfl | hm, hn⟩
        · exact False.elim (hn h)
        · exact ⟨hm, hn⟩
    · rw [unseenKeys, ite_eq_right h]
      simp only [List.mem_cons, ih, not_or]
      constructor
      · rintro (rfl | ⟨hm, _, hn⟩)
        · exact ⟨Or.inl rfl, h⟩
        · exact ⟨Or.inr hm, hn⟩
      · rintro ⟨rfl | hm, hn⟩
        · exact Or.inl rfl
        · by_cases heq : key = head
          · exact Or.inl heq
          · exact Or.inr ⟨hm, heq, hn⟩

theorem unseenKeys_unique (seen inputs : List Key) :
    (unseenKeys seen inputs).Nodup := by
  induction inputs generalizing seen with
  | nil => simp [unseenKeys]
  | cons head tail ih =>
    by_cases h : head ∈ seen
    · simpa [unseenKeys, h] using ih seen
    · rw [unseenKeys, ite_eq_right h, List.nodup_cons]
      exact ⟨fun hm => (unseenKeys_membership.mp hm).2 (by simp), ih (head :: seen)⟩

theorem firstOccurrences_preserve_keys (inputs : List Key) (key : Key) :
    key ∈ unseenKeys [] inputs ↔ key ∈ inputs := by
  simp [unseenKeys_membership]

theorem unseenKeys_is_sublist (seen inputs : List Key) :
    (unseenKeys seen inputs).Sublist inputs := by
  induction inputs generalizing seen with
  | nil => exact List.Sublist.slnil
  | cons head tail ih =>
    by_cases h : head ∈ seen
    · rw [unseenKeys, ite_eq_left h]
      exact (ih seen).cons head
    · rw [unseenKeys, ite_eq_right h]
      exact (ih (head :: seen)).cons_cons head

end Deduplication

/-- The output is reconstructed from the original inputs, even though work was deduplicated. -/
def restoreOrder (lookup : Key → Value) (inputs : List Key) : List Value := inputs.map lookup

theorem restoreOrder_alignment (lookup : Key → Value) (inputs : List Key) (index : Nat) :
    (restoreOrder lookup inputs)[index]? = inputs[index]?.map lookup := by
  simp [restoreOrder]

theorem restoreOrder_length (lookup : Key → Value) (inputs : List Key) :
    (restoreOrder lookup inputs).length = inputs.length := by
  simp [restoreOrder]

/-- Reject wrong-length mapper results before handing any pairs to the backend. -/
def cachePairs (keys : List Key) (results : List Value) : Option (List (Key × Value)) :=
  if keys.length = results.length then some (keys.zip results) else none

theorem cachePairs_rejects_length_mismatch {keys : List Key} {results : List Value}
    (h : keys.length ≠ results.length) : cachePairs keys results = none := by
  simp [cachePairs, h]

theorem cachePairs_cardinality {keys : List Key} {results : List Value}
    {pairs : List (Key × Value)} (h : cachePairs keys results = some pairs) :
    pairs.length = keys.length := by
  unfold cachePairs at h
  split at h
  · rename_i sameLength
    simp only [Option.some.injEq] at h
    rw [← h, List.length_zip, sameLength, Nat.min_self]
  · contradiction

theorem cached_none_is_present (get : Key → Option (Option Value)) (key : Key)
    (h : get key = some none) : get key ≠ none := by simp [h]

/-- Decisions for the recovery loop, after checking the remaining keys under the lock. -/
inductive RecoveryDecision (Key : Type)
  | finish (keys : List Key)
  | wait (key : Key)
  | done
deriving DecidableEq

def recoveryDecision (reclaimed blocked : List Key) : RecoveryDecision Key :=
  match reclaimed, blocked with
  | key :: rest, _ => .finish (key :: rest)
  | [], key :: _ => .wait key
  | [], [] => .done

/-- A blocked recovery call holds no reclaimed keys. -/
theorem recovery_wait_without_owned {reclaimed blocked : List Key} {key : Key}
    (h : recoveryDecision reclaimed blocked = .wait key) : reclaimed = [] := by
  cases reclaimed <;> simp_all [recoveryDecision]

/-- Wait edges point to callers that still own a key. In the recovery model a
waiting call cannot itself be the target of another wait edge. -/
theorem wait_target_cannot_itself_wait {owned blocked : List Key} {waitingFor ownedKey : Key}
    (waits : recoveryDecision owned blocked = .wait waitingFor) : ownedKey ∉ owned := by
  simp [recovery_wait_without_owned waits]

/-- Releasing the currently claimed event opens that key for rescue. An async
finalizer signals its own event even when the registered event has changed. -/
def releasedOwner (registered : Option Nat) (event : Nat) : Option Nat :=
  if registered = some event then none else registered

theorem failed_owner_releases_key (token : Nat) :
    releasedOwner (some token) token = none := by simp [releasedOwner]

theorem stale_event_preserves_new_owner (old current : Nat) (h : old ≠ current) :
    releasedOwner (some current) old = some current := by
  simp [releasedOwner, Ne.symm h]

/-- The amount of work admitted by an async semaphore, across cache calls. -/
def admitBatch (limit running : Nat) : Nat := if running < limit then running + 1 else running

theorem semaphore_bound {limit running : Nat} (h : running ≤ limit) :
    admitBatch limit running ≤ limit := by
  unfold admitBatch
  split <;> omega

def progressEnabled (showProgress hasNotebookKernel : Bool) : Bool :=
  showProgress && hasNotebookKernel

theorem progress_requires_notebook (requested : Bool) :
    progressEnabled requested false = false := by simp [progressEnabled]

/-- Cache size selection, before any provider-specific request planning. -/
def chunkSize (setting : Option Int) (suggested remaining : Nat) : Nat :=
  match setting with
  | none => min suggested remaining
  | some size => if 0 < size then size.toNat else remaining

theorem adaptive_chunk_le_remaining (suggested remaining : Nat) :
    chunkSize none suggested remaining ≤ remaining := Nat.min_le_right _ _

theorem fixed_chunk_size {size : Int} (positive : 0 < size) (suggested remaining : Nat) :
    chunkSize (some size) suggested remaining = size.toNat := by simp [chunkSize, positive]

theorem nonpositive_selects_remaining {size : Int} (h : size ≤ 0) (suggested remaining : Nat) :
    chunkSize (some size) suggested remaining = remaining := by
  have hn : ¬0 < size := by omega
  simp [chunkSize, hn]

/-- Recognized request size errors can split a chunk at most 16 levels deep. -/
def maySplit (isSizeError : Bool) (items depth : Nat) : Bool :=
  isSizeError && decide (1 < items) && decide (depth < 16)

theorem split_children_nonempty {items depth : Nat} {sizeError : Bool}
    (h : maySplit sizeError items depth = true) :
    0 < items / 2 ∧ 0 < items - items / 2 ∧ depth + 1 ≤ 16 := by
  simp [maySplit] at h
  omega

theorem split_preserves_input_order (keys : List Key) :
    keys.take (keys.length / 2) ++ keys.drop (keys.length / 2) = keys := List.take_append_drop _ _

/-- LRU retention models the quiescent suffix, with oldest entries first. -/
def pruneOldest (limit active : Nat) (entries : List Value) : List Value :=
  if active = 0 then entries.drop (entries.length - limit) else entries

theorem retention_applies_at_quiescence (limit : Nat) (entries : List Value) :
    (pruneOldest limit 0 entries).length ≤ limit := by
  simp [pruneOldest]
  omega

theorem retention_preserves_active_results {active : Nat} (limit : Nat) (entries : List Value)
    (h : active ≠ 0) : pruneOldest limit active entries = entries := by
  simp [pruneOldest, h]

/-- A persistent cache distinguishes typed identities. The payload abstracts
the scalar's lossless canonical serialization rather than Python numeric equality. -/
inductive PersistentKey
  | boolean (value : Bool)
  | text (value : String)
  | integer (value : Int)
  | floatHex (value : String)
  | bytes (value : ByteArray)
  | tuple (items : List PersistentKey)

theorem persistent_boolean_and_integer_keys_differ (flag : Bool) (number : Int) :
    PersistentKey.boolean flag ≠ PersistentKey.integer number := by simp

structure PersistentBackend (Row : Type) where
  rows : List Row
  connected : Bool

def closePersistent {Row : Type} (cache : PersistentBackend Row) : PersistentBackend Row :=
  { cache with connected := false }

def clearPersistent {Row : Type} (cache : PersistentBackend Row) : PersistentBackend Row :=
  { cache with rows := [] }

theorem persistent_close_preserves_rows {Row : Type} (cache : PersistentBackend Row) :
    (closePersistent cache).rows = cache.rows := rfl

theorem persistent_clear_removes_rows {Row : Type} (cache : PersistentBackend Row) :
    (clearPersistent cache).rows = [] := rfl

end Cache

section Requests
variable {Item Value : Type}

/-- Greedy request packing with an opaque tokenizer/encoding cost function.
The planner finishes and checks the whole input before its caller sends requests. -/
def pack (fits : List Item → Bool) (current : List Item) : List Item → Option (List (List Item))
  | [] => some (if current.isEmpty then [] else [current])
  | input :: rest =>
    if fits (current ++ [input]) then
      pack fits (current ++ [input]) rest
    else if !current.isEmpty && fits [input] then
      (pack fits [input] rest).map (current :: ·)
    else none

theorem pack_preserves_order (fits : List Item → Bool) (current inputs : List Item)
    {requests : List (List Item)} (h : pack fits current inputs = some requests) :
    requests.flatten = current ++ inputs := by
  induction inputs generalizing current requests with
  | nil =>
    cases current <;> simp [pack] at h <;> subst requests <;> simp_all
  | cons input rest ih =>
    unfold pack at h
    split at h
    · simpa [List.append_assoc] using ih _ h
    · split at h
      · cases hp : pack fits [input] rest with
        | none => simp [hp] at h
        | some packed =>
          simp [hp] at h
          subst requests
          simpa using ih [input] hp
      · contradiction

theorem pack_requests_fit (fits : List Item → Bool) (current inputs : List Item)
    (hCurrent : current ≠ [] → fits current = true) {requests : List (List Item)}
    (h : pack fits current inputs = some requests) :
    ∀ request ∈ requests, request ≠ [] ∧ fits request = true := by
  induction inputs generalizing current requests with
  | nil =>
    cases current <;> simp [pack] at h <;> subst requests <;> simp_all
  | cons input rest ih =>
    unfold pack at h
    split at h
    · rename_i hFit
      exact ih _ (fun _ => hFit) h
    · split at h
      · rename_i hNext
        simp at hNext
        cases hp : pack fits [input] rest with
        | none => simp [hp] at h
        | some packed =>
          simp [hp] at h
          subst requests
          intro request hm
          rcases List.mem_cons.mp hm with rfl | hm
          · exact ⟨hNext.1, hCurrent hNext.1⟩
          · exact ih _ (fun _ => hNext.2) hp _ hm
      · contradiction

structure EmbeddingBudget where
  maxInputs : Nat := 2048
  maxInputTokens : Nat := 8192
  maxRequestTokens : Nat := 300000

def embeddingFits (limits : EmbeddingBudget) (tokens : List Nat) : Bool :=
  decide (tokens.length ≤ limits.maxInputs) &&
    tokens.all (fun count => decide (0 < count ∧ count ≤ limits.maxInputTokens)) &&
    decide (tokens.sum ≤ limits.maxRequestTokens)

theorem embedding_requests_respect_limits (limits : EmbeddingBudget) (tokens : List Nat)
    {requests : List (List Nat)} (plan : pack (embeddingFits limits) [] tokens = some requests) :
    ∀ request ∈ requests, request ≠ [] ∧ request.length ≤ limits.maxInputs ∧
      (∀ count ∈ request, 0 < count ∧ count ≤ limits.maxInputTokens) ∧
      request.sum ≤ limits.maxRequestTokens := by
  intro request hm
  obtain ⟨hn, hf⟩ := pack_requests_fit _ [] tokens (by simp) plan request hm
  simp [embeddingFits, List.all_eq_true] at hf
  exact ⟨hn, hf.1.1, hf.1.2, hf.2⟩

theorem invalid_embedding_input_rejects_plan (limits : EmbeddingBudget) (tokens : List Nat)
    (count : Nat) (hm : count ∈ tokens) (invalid : count = 0 ∨
      count > limits.maxInputTokens ∨ count > limits.maxRequestTokens) :
    pack (embeddingFits limits) [] tokens = none := by
  cases hp : pack (embeddingFits limits) [] tokens with
  | none => rfl
  | some requests =>
    have flat := pack_preserves_order _ [] tokens hp
    have hf : count ∈ requests.flatten := by simpa [flat] using hm
    obtain ⟨req, hr, hc⟩ := List.mem_flatten.mp hf
    obtain ⟨_, _, hb, hSum⟩ := embedding_requests_respect_limits limits tokens hp req hr
    have hCount := hb count hc
    have hLe : count ≤ req.sum := by
      obtain ⟨pre, post, rfl⟩ := List.append_of_mem hc
      simp
      omega
    omega

structure ResponseBudget where
  maxRequestTokens : Nat := 128000
  maxInputs : Nat := 128
  outputPerInput : Nat := 256
  validationFeedback : Nat := 256

def responseCost (limits : ResponseBudget) (mayCorrect : Bool)
    (instructionTokens schemaTokens envelopeTokens inputCount maxOutput : Nat) : Nat :=
  instructionTokens + schemaTokens + envelopeTokens + 32 +
    (if mayCorrect then limits.validationFeedback else 0) +
    max maxOutput (limits.outputPerInput * inputCount)

def responseFits (limits : ResponseBudget) (mayCorrect : Bool)
    (instructionTokens schemaTokens maxOutput : Nat) (envelope : List Item → Nat)
    (inputs : List Item) : Bool :=
  decide (inputs.length ≤ limits.maxInputs) &&
  decide (responseCost limits mayCorrect instructionTokens schemaTokens (envelope inputs)
    inputs.length maxOutput ≤ limits.maxRequestTokens)

theorem responses_respect_estimate (limits : ResponseBudget) (mayCorrect : Bool)
    (instructionTokens schemaTokens maxOutput : Nat) (envelope : List Item → Nat) (inputs : List Item)
    {requests : List (List Item)}
    (plan : pack (responseFits limits mayCorrect instructionTokens schemaTokens maxOutput envelope)
      [] inputs = some requests) :
    ∀ request ∈ requests, request.length ≤ limits.maxInputs ∧
      responseCost limits mayCorrect instructionTokens schemaTokens (envelope request)
        request.length maxOutput ≤ limits.maxRequestTokens := by
  intro request hm
  obtain ⟨_, hf⟩ := pack_requests_fit _ [] inputs (by simp) plan request hm
  simpa [responseFits] using hf

theorem responses_reserve_explicit_output (limits : ResponseBudget) (correction : Bool)
    (instructions schema envelope inputs maxOutput : Nat) :
    maxOutput ≤ responseCost limits correction instructions schema envelope inputs maxOutput := by
  have h := Nat.le_max_left maxOutput (limits.outputPerInput * inputs)
  simp [responseCost]
  omega

theorem response_correction_must_fit (fits : List Item → Bool) (inputs : List Item)
    {request : List Item} (plan : pack fits [] inputs = some [request]) :
    request = inputs ∧ fits inputs = true := by
  have order := pack_preserves_order fits [] inputs plan
  have admissible := pack_requests_fit fits [] inputs (by simp) plan request (by simp)
  simp_all

/-- The Python guards combine equal lengths with equal sets. For unique
request IDs this implies a true permutation, excluding duplicate replies. -/
theorem exact_ids_from_equal_length_and_set {expected received : List Nat}
    (expectedUnique : expected.Nodup) (lengths : received.length = expected.length)
    (covered : ∀ id, id ∈ expected ↔ id ∈ received) :
    received.Perm expected := by
  have subset : expected ⊆ unseenKeys [] received := by
    intro id hm
    exact (firstOccurrences_preserve_keys received id).mpr ((covered id).mp hm)
  have shorter := expectedUnique.length_le_of_subset subset
  have dedupEq : unseenKeys [] received = received :=
    (unseenKeys_is_sublist [] received).eq_of_length_le (lengths ▸ shorter)
  have receivedUnique := unseenKeys_unique [] received
  rw [dedupEq] at receivedUnique
  exact (List.perm_ext_iff_of_nodup receivedUnique expectedUnique).mpr (fun id => (covered id).symm)

theorem exact_ids_reject_duplicates {expected received : List Nat}
    (expectedUnique : expected.Nodup) (valid : received.Perm expected) : received.Nodup :=
  expectedUnique.perm valid.symm

theorem exact_ids_reject_missing_or_unknown {expected received : List Nat}
    (valid : received.Perm expected) (id : Nat) : id ∈ received ↔ id ∈ expected := valid.mem_iff

/-- Missing parsed output yields a nullable output at each input position. -/
def alignParsed (ids : List Nat) (rows : Option (List (Nat × Value))) : List (Option Value) :=
  ids.map (fun id => (rows.getD []).lookup id)

theorem no_parsed_output_retains_input_positions (ids : List Nat) :
    alignParsed (Value := Value) ids none = List.replicate ids.length none := by
  induction ids <;> simp_all [alignParsed, List.replicate_succ]

theorem parsed_result_follows_request_order (ids : List Nat) (rows : Option (List (Nat × Value)))
    (index : Nat) :
    (alignParsed ids rows)[index]? = ids[index]?.map (fun id => (rows.getD []).lookup id) := by
  simp [alignParsed]

end Requests

section Retries

inductive TransportOwner
  | sdk | library
deriving DecidableEq

def transportOwner (explicitPolicy : Bool) : TransportOwner :=
  if explicitPolicy then .library else .sdk

def sdkRetries (explicitPolicy : Bool) (configuredRetries : Nat) : Nat :=
  if explicitPolicy then 0 else configuredRetries

theorem explicit_policy_has_single_owner (configuredRetries : Nat) :
    transportOwner true = .library ∧ sdkRetries true configuredRetries = 0 := by simp [transportOwner, sdkRetries]

theorem default_preserves_sdk_retry_settings (configuredRetries : Nat) :
    transportOwner false = .sdk ∧ sdkRetries false configuredRetries = configuredRetries := by
  simp [transportOwner, sdkRetries]

inductive TransportFailure
  | connection
  | status (code : Nat) (serverForbidsRetry : Bool)
  | other

def isRetryable : TransportFailure → Bool
  | .connection => true
  | .status code forbidden => !forbidden && decide (code = 408 ∨ code = 409 ∨ code = 429 ∨ 500 ≤ code)
  | .other => false

inductive RetryDecision
  | propagate | deadline | wait (delay : Nat)
deriving DecidableEq

/-- Time units are exact ticks, abstracting the runtime's clock and random sampler.
A server wait above the local cap propagates the original error. -/
def retryDecision (failure : TransportFailure) (remaining : Option Nat)
    (attemptsLeft maxDelay localJitter : Nat) (serverWait : Option Nat) : RetryDecision :=
  if !isRetryable failure then .propagate
  else if remaining = some 0 then .deadline
  else if attemptsLeft = 0 then .propagate
  else
    let delay := serverWait.getD localJitter
    if maxDelay < delay then .propagate
    else if remaining.any (· ≤ delay) then .deadline
    else .wait delay

theorem retry_wait_is_capped {f : TransportFailure} {remaining server : Option Nat}
    {attemptsLeft maxDelay jitter delay : Nat}
    (waits : retryDecision f remaining attemptsLeft maxDelay jitter server = .wait delay) :
    delay ≤ maxDelay ∧ delay = server.getD jitter ∧ attemptsLeft > 0 := by
  by_cases hr : isRetryable f = true <;>
    by_cases hz : remaining = some 0 <;>
    by_cases ha : attemptsLeft = 0 <;>
    by_cases hc : maxDelay < server.getD jitter <;>
    by_cases ht : remaining.any (· ≤ server.getD jitter) = true <;>
    simp [retryDecision, hr, hz, ha, hc, ht] at waits
  subst delay
  omega

theorem retry_wait_strictly_before_deadline {f : TransportFailure} {remaining : Nat}
    {server : Option Nat} {attemptsLeft maxDelay jitter delay : Nat}
    (waits : retryDecision f (some remaining) attemptsLeft maxDelay jitter server = .wait delay) :
    delay < remaining := by
  by_cases hr : isRetryable f = true <;>
    by_cases hz : remaining = 0 <;>
    by_cases ha : attemptsLeft = 0 <;>
    by_cases hc : maxDelay < server.getD jitter <;>
    by_cases ht : remaining ≤ server.getD jitter <;>
    simp [retryDecision, hr, hz, ha, hc, ht] at waits
  subst delay
  omega

theorem retry_after_above_cap_propagates {f : TransportFailure} {remaining : Option Nat}
    {attemptsLeft maxDelay jitter delay : Nat}
    (nonexpired : remaining ≠ some 0) (above : maxDelay < delay) :
    retryDecision f remaining attemptsLeft maxDelay jitter (some delay) = .propagate := by
  by_cases hs : isRetryable f <;>
    by_cases ha : attemptsLeft = 0 <;> simp [retryDecision, hs, ha, nonexpired, above]

theorem status_retry_veto (code : Nat) : isRetryable (.status code true) = false := by simp [isRetryable]

/-- Bound transport attempts across one logical request and its validation corrections. -/
theorem attempt_budget_composes (perRequest : Nat) (attempts : List Nat)
    (bounded : ∀ n ∈ attempts, n ≤ perRequest) : attempts.sum ≤ attempts.length * perRequest := by
  induction attempts with
  | nil => simp
  | cons n rest ih =>
    simp only [List.sum_cons, List.length_cons, Nat.succ_mul]
    have head := bounded n (by simp)
    have tail := ih (fun m hm => bounded m (List.mem_cons_of_mem n hm))
    omega

theorem response_http_attempt_bound {attempts : List Nat} (corrections perRequest : Nat)
    (roundLimit : attempts.length ≤ corrections + 1)
    (transportLimit : ∀ n ∈ attempts, n ≤ perRequest) :
    attempts.sum ≤ (corrections + 1) * perRequest :=
  Nat.le_trans (attempt_budget_composes _ _ transportLimit)
    (Nat.mul_le_mul_right perRequest roundLimit)

end Retries

section Media

inductive Media
  | literal | localText | localImage | localDocument | localAudio
  | remoteImage | remoteDocument | remoteAudio

inductive MediaRoute
  | batchedText | inlineImage | temporaryUpload | remoteUrl | rejected
deriving DecidableEq

def mediaRoute : Media → MediaRoute
  | .literal | .localText => .batchedText
  | .localImage => .inlineImage
  | .localDocument => .temporaryUpload
  | .remoteImage | .remoteDocument => .remoteUrl
  | .localAudio | .remoteAudio => .rejected

theorem only_local_documents_upload (input : Media)
    (routes : mediaRoute input = .temporaryUpload) : input = .localDocument := by
  cases input <;> simp_all [mediaRoute]

theorem audio_files_and_urls_rejected :
    mediaRoute .localAudio = .rejected ∧ mediaRoute .remoteAudio = .rejected := by decide

/-- A second read is accepted only for a first ctime-only transition. The
caller identifies stable metadata, continuity, and equality of content. -/
def stableFileRead (firstStable firstOnlyCtime continuous secondStable sameRead : Bool) : Bool :=
  firstStable || (firstOnlyCtime && continuous && secondStable && sameRead)

theorem changed_ctime_requires_one_identical_stable_read
    {onlyCtime continuous stable equalRead : Bool}
    (accepted : stableFileRead false onlyCtime continuous stable equalRead = true) :
    onlyCtime = true ∧ continuous = true ∧ stable = true ∧ equalRead = true := by
  simpa [stableFileRead, and_assoc] using accepted

/-- A key carries the exact path and the verified digest. Digest comparison is
modeled as equality, leaving cryptography and filesystem I/O external. -/
def fileSnapshotMatches {Path Digest : Type} [DecidableEq Path] [DecidableEq Digest]
    (cached actual : Path × Digest) : Bool := decide (cached = actual)

theorem file_snapshot_rejects_changed_digest {Path Digest : Type}
    [DecidableEq Path] [DecidableEq Digest] (path : Path) (before after : Digest)
    (changed : before ≠ after) : fileSnapshotMatches (path, before) (path, after) = false := by
  simp [fileSnapshotMatches, changed]

inductive ResponseOutcome
  | success | failed | cancelled

/-- Cleanup is an attempted SDK operation for a request-owned upload, whichever
way the Responses phase finishes. Provider success is external. -/
def cleanupRequired (route : MediaRoute) (_outcome : ResponseOutcome) : Bool :=
  decide (route = .temporaryUpload)

theorem request_upload_cleanup_on_either_outcome (endState : ResponseOutcome) :
    cleanupRequired .temporaryUpload endState = true := by simp [cleanupRequired]

theorem remote_url_does_not_create_request_upload (endState : ResponseOutcome) :
    cleanupRequired .remoteUrl endState = false := by simp [cleanupRequired]

end Media

section Authentication

inductive ExplicitClient
  | environment | client | fabric
deriving DecidableEq

inductive AuthRoute
  | customClient | fabric | openAIKey | azureKey | servicePrincipal | defaultAzureCredential
deriving DecidableEq

inductive AuthError
  | missingCredentials | incompleteIdentity | keyVaultError
deriving DecidableEq

inductive SecretLookup
  | unset | found | failed
deriving DecidableEq

/-- Environment values abstract whether the respective fields are usable.
An explicitly supplied secret has precedence. A configured but failing Fabric
Key Vault lookup cannot fall back to the default identity. -/
def selectSecret (hasExplicitSecret inFabric : Bool) (vault : SecretLookup) : SecretLookup :=
  if hasExplicitSecret then .found
  else if inFabric then vault
  else .unset

def chooseEntra (secret : SecretLookup) (hasTenant hasClient : Bool) : Except AuthError AuthRoute :=
  match secret with
  | .unset => .ok .defaultAzureCredential
  | .failed => .error .keyVaultError
  | .found => if hasTenant && hasClient then .ok .servicePrincipal else .error .incompleteIdentity

def selectAuth (explicit : ExplicitClient) (usableOpenAIKey azureURL usableAzureKey : Bool)
    (secret : SecretLookup) (hasTenant hasClient : Bool) : Except AuthError AuthRoute :=
  match explicit with
  | .client => .ok .customClient
  | .fabric => .ok .fabric
  | .environment =>
    if usableOpenAIKey then .ok .openAIKey
    else if azureURL then
      if usableAzureKey then .ok .azureKey else chooseEntra secret hasTenant hasClient
    else .error .missingCredentials

theorem explicit_auth_overrides_environment (source : ExplicitClient) (h : source ≠ .environment)
    (openAI azureUrl azureKey : Bool) (secret : SecretLookup) (tenant app : Bool) :
    selectAuth source openAI azureUrl azureKey secret tenant app =
      selectAuth source false false false .unset false false := by
  cases source <;> simp_all [selectAuth]

theorem openai_key_precedes_azure (azureUrl azureKey : Bool) (secret : SecretLookup) (tenant app : Bool) :
    selectAuth .environment true azureUrl azureKey secret tenant app = .ok .openAIKey := by
  simp [selectAuth]

theorem azure_requires_endpoint (azureKey : Bool) (secret : SecretLookup) (tenant app : Bool) :
    selectAuth .environment false false azureKey secret tenant app = .error .missingCredentials := by
  simp [selectAuth]

theorem azure_key_precedes_entra (secret : SecretLookup) (tenant app : Bool) :
    selectAuth .environment false true true secret tenant app = .ok .azureKey := by simp [selectAuth]

theorem explicit_secret_bypasses_vault (fabric : Bool) (vault : SecretLookup) :
    selectSecret true fabric vault = .found := by simp [selectSecret]

theorem vault_failure_is_terminal (tenant app : Bool) :
    selectAuth .environment false true false (selectSecret false true .failed) tenant app =
      .error .keyVaultError := by simp [selectAuth, selectSecret, chooseEntra]

theorem service_principal_requires_tenant_and_client {tenant app : Bool}
    (accepted : selectAuth .environment false true false .found tenant app = .ok .servicePrincipal) :
    tenant = true ∧ app = true := by
  cases tenant <;> cases app <;> simp_all [selectAuth, chooseEntra]

/-- Fabric resolves supported options from the merged SDK body. An extra body
option overrides the top-level choice before restrictions are checked. -/
def fabricAllows (store previousId extraStore extraPreviousId : Option Bool) : Bool :=
  !(extraStore.or store).getD false &&
    !(extraPreviousId.or previousId).getD false

theorem fabric_rejects_extra_body_storage (store previous extraPrevious : Option Bool) :
    fabricAllows store previous (some true) extraPrevious = false := by simp [fabricAllows]

theorem fabric_rejects_extra_body_previous_id (store previous extraStore : Option Bool) :
    fabricAllows store previous extraStore (some true) = false := by simp [fabricAllows]

end Authentication

/-- Finite Python conformance probes drawn from the same definitions as the proofs. -/
def conformanceJson : Lean.Json := Lean.Json.mkObj [
  ("retryStatuses", Lean.toJson (
    [200, 400, 401, 403, 404, 408, 409, 413, 429, 499, 500, 502, 599].flatMap fun status =>
      [false, true].map fun veto => Lean.Json.mkObj [
        ("status", Lean.toJson status),
        ("veto", Lean.toJson veto),
        ("retryable", Lean.toJson (isRetryable (.status status veto)))])),
  ("embeddingPacking", Lean.toJson (
    [[], [1], [2, 2, 2, 1], [3, 2, 3, 2], [4, 4, 2], [5], [1, 0], [3, 2, 2, 2, 1]]
      |>.map fun tokens => Lean.Json.mkObj [
        ("tokens", Lean.toJson tokens),
        ("requests", Lean.toJson (pack (embeddingFits {
          maxInputs := 3, maxInputTokens := 4, maxRequestTokens := 5 }) [] tokens))]))
  ]

end OpenAIVec.Execution
