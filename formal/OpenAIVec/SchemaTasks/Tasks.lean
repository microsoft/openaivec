import OpenAIVec.SchemaTasks.Inference
import OpenAIVec.SchemaTasks.Shape

namespace OpenAIVec.SchemaTasks

structure PreparedTask (α : Type) where
  instructions : String
  responseFormat : α

private def required (name : String) (shape : Shape) : String × Bool × Shape :=
  (name, true, shape)

private def optional (name : String) (shape : Shape) : String × Bool × Shape :=
  (name, false, shape)

private def category (choices : List String) : Shape := .text (some choices)
private def unitInterval : Shape := .real (some 0) (some 1)
private def polarityInterval : Shape := .real (some (-1)) (some 1)
private def textList : Shape := .array (.text none)

def translationCodes : List String :=
  ["en", "de", "nl", "sv", "da", "no", "es", "fr", "it", "pt", "ro", "ca", "ru", "pl", "cs", "sk",
   "uk", "bg", "hr", "sr", "ja", "ko", "zh", "zh_tw", "hi", "bn", "te", "ta", "ur", "th", "vi", "id",
   "ms", "tl", "ar", "he", "fa", "tr", "sw", "am", "fi", "hu", "et", "lv", "lt", "el", "is", "eu",
   "cy", "ga", "mt"]

def selectedTranslations (codes : List String) : Prop :=
  codes ≠ [] ∧ codes.Nodup ∧ ∀ code ∈ codes, code ∈ translationCodes

def translationFields (codes : List String) : List (String × Bool × Shape) :=
  codes.map (fun code => required code (.text none))

theorem default_translation_uses_51_unique_codes :
    translationCodes.length = 51 ∧ translationCodes.Nodup := by decide

theorem translation_output_has_exact_requested_keys (codes : List String) :
    (translationFields codes).map Prod.fst = codes := by
  simp [translationFields, required, Function.comp_def]

theorem translation_fields_are_required {codes : List String} {code : String}
    (selected : code ∈ codes) : (code, true, Shape.text none) ∈ translationFields codes :=
  List.mem_map.mpr ⟨code, selected, rfl⟩

theorem translated_output_rejects_unrequested_key {codes : List String} {entries : List (String × Value)}
    {key : String} {value : Value} (accepted : Accepts (.object (translationFields codes)) (.object entries))
    (unknown : key ∉ codes) : (key, value) ∉ entries := by
  intro present
  apply unknown_key_rejected present _ accepted
  intro field member same
  change field.1 = key at same
  apply unknown
  rw [← translation_output_has_exact_requested_keys codes, ← same]
  exact List.mem_map.mpr ⟨field, member, rfl⟩

def pythonTranslationAttribute (code : String) : String := if code == "is" then "is_" else code

theorem icelandic_alias_is_supported :
    "is" ∈ translationCodes ∧ pythonTranslationAttribute "is" = "is_" := by decide

def morphologyAligned (tokens posTags lemmas features : List String) : Prop :=
  tokens.length = posTags.length ∧ tokens.length = lemmas.length ∧ tokens.length = features.length

theorem morphology_common_index {tokens posTags lemmas features : List String} {position : Nat}
    (aligned : morphologyAligned tokens posTags lemmas features) (inTokens : position < tokens.length) :
    position < posTags.length ∧ position < lemmas.length ∧ position < features.length := by
  rcases aligned with ⟨pos, lem, morph⟩
  exact ⟨pos ▸ inTokens, lem ▸ inTokens, morph ▸ inTokens⟩

def sentimentAligned (emotions : List String) (scores : List Rat) : Prop :=
  emotions.length = scores.length

theorem sentiment_common_index {emotions : List String} {scores : List Rat} {position : Nat}
    (aligned : sentimentAligned emotions scores) (inEmotions : position < emotions.length) :
    position < scores.length := aligned ▸ inEmotions

def responseStyles : List String := ["empathetic", "professional", "friendly", "formal", "apologetic", "solution_focused"]

theorem configured_style_is_valid_tone {style : String} (configured : style ∈ responseStyles) :
    Accepts (category responseStyles) (.text style) :=
  exact_enum_membership.mpr configured

structure UrgencyOptions where
  levels : List String
  responseTimes : List (String × String)
  tiers : List String

def defaultUrgency : UrgencyOptions := {
  levels := ["critical", "high", "medium", "low"]
  responseTimes := [("critical", "immediate"), ("high", "within_1_hour"), ("medium", "within_4_hours"),
    ("low", "within_24_hours")]
  tiers := ["enterprise", "premium", "standard", "basic"]
}

def validUrgencyOptions (options : UrgencyOptions) : Prop :=
  options.levels ≠ [] ∧ options.responseTimes ≠ [] ∧ options.tiers ≠ [] ∧
  (∀ level, level ∈ options.levels ↔ level ∈ options.responseTimes.map Prod.fst) ∧
  ∀ label ∈ options.levels ++ options.responseTimes.map Prod.snd ++ options.tiers, nonBlank label = true

def urgencyTimes (options : UrgencyOptions) : List String :=
  enumChoices (options.responseTimes.map Prod.snd)

def urgencyShape (options : UrgencyOptions) : Shape := .object [
  required "urgency_level" (category options.levels),
  required "urgency_score" unitInterval,
  required "response_time" (category (urgencyTimes options)),
  required "escalation_required" .boolean,
  required "urgency_indicators" textList,
  required "business_impact" (category ["none", "low", "medium", "high", "critical"]),
  required "customer_tier" (category options.tiers),
  required "reasoning" .text,
  required "sla_compliance" .boolean]

theorem urgency_has_one_mapping_domain {options : UrgencyOptions} (valid : validUrgencyOptions options)
    (level : String) : level ∈ options.levels ↔ level ∈ options.responseTimes.map Prod.fst :=
  valid.2.2.2.1 level

theorem configured_urgency_times_are_exact {options : UrgencyOptions} {time : String} :
    Accepts (category (urgencyTimes options)) (.text time) ↔ time ∈ options.responseTimes.map Prod.snd :=
  exact_enum_membership.trans enum_membership_preserved

theorem urgency_preserves_custom_non_english_label (options : UrgencyOptions) (label : String)
    (configured : label ∈ options.levels) : Accepts (category options.levels) (.text label) :=
  exact_enum_membership.mpr configured

def imputationExampleLimit : Nat := 8
def imputationCharacterBudget : Nat := 6000
def imputationTokenBudget : Nat := 1500

structure SampleBudget where
  examples : Nat
  characters : Nat
  tokens : Nat

def admitExample (maximum : Nat) (used : SampleBudget) (characters tokens : Nat) : Option SampleBudget :=
  if used.examples < maximum ∧ used.characters + characters ≤ imputationCharacterBudget ∧
      used.tokens + tokens ≤ imputationTokenBudget then
    some ⟨used.examples + 1, used.characters + characters, used.tokens + tokens⟩
  else none

theorem imputation_admission_respects_all_budgets {maximum characters tokens : Nat} {used next : SampleBudget}
    (accepted : admitExample maximum used characters tokens = some next) :
    next.examples ≤ maximum ∧ next.characters ≤ imputationCharacterBudget ∧ next.tokens ≤ imputationTokenBudget := by
  unfold admitExample at accepted
  split at accepted
  · rename_i limits
    cases accepted
    rcases limits with ⟨count, chars, toks⟩
    exact ⟨Nat.succ_le_of_lt count, chars, toks⟩
  · contradiction

structure TaskModel where
  domain : String
  name : String
  modelName : String
  shape : Shape

def TaskModel.key (taskModel : TaskModel) : String :=
  taskModel.domain ++ "." ++ taskModel.name

private def dependencyRelation : Shape := .object [
  required "head" .text, required "dependent" .text, required "relation" .text,
  required "head_pos" .integer, required "dependent_pos" .integer]

private def keyword : Shape := .object [
  required "text" .text, required "score" unitInterval, required "frequency" (.integer (some 0) none),
  optional "context" (nullable .text)]

private def entity : Shape := .object [
  required "text" .text, required "label" .text, required "start" .integer, required "end" .integer,
  optional "confidence" (nullable unitInterval)]

def taskCatalog : List TaskModel := [
  ⟨"customer_support", "customer_sentiment", "CustomerSentiment", .object [
    required "sentiment" (category ["positive", "negative", "neutral", "mixed"]),
    required "satisfaction_level" (category ["very_satisfied", "satisfied", "neutral", "dissatisfied", "very_dissatisfied"]),
    required "emotional_state" (category ["happy", "frustrated", "angry", "disappointed", "confused", "grateful", "worried"]),
    required "confidence" unitInterval,
    required "churn_risk" (category ["low", "medium", "high", "critical"]),
    required "sentiment_intensity" unitInterval,
    required "polarity_score" polarityInterval,
    required "tone_indicators" textList,
    required "relationship_status" (category ["new", "loyal", "at_risk", "detractor", "advocate"]),
    required "response_approach" (category ["empathetic", "professional", "solution_focused", "escalation_required"])]⟩,
  ⟨"customer_support", "inquiry_classification", "InquiryClassification", .object [
    required "category" .text, required "subcategory" .text, required "confidence" unitInterval,
    required "routing" .text, required "keywords" textList,
    required "priority" (category ["low", "medium", "high", "urgent"]),
    required "business_context_match" .boolean]⟩,
  ⟨"customer_support", "inquiry_summary", "InquirySummary", .object [
    required "summary" .text, required "main_issue" .text, required "secondary_issues" textList,
    required "customer_background" .text, required "actions_taken" textList, required "timeline" .text,
    required "impact_description" .text,
    required "resolution_status" (category ["not_started", "in_progress", "needs_escalation", "resolved"]),
    required "key_details" textList, required "follow_up_needed" .boolean, required "summary_confidence" unitInterval]⟩,
  ⟨"customer_support", "intent_analysis", "IntentAnalysis", .object [
    required "primary_intent" (category ["get_help", "make_purchase", "cancel_service", "get_refund",
      "report_issue", "seek_information", "request_feature", "provide_feedback"]),
    required "secondary_intents" textList,
    required "action_required" (category ["provide_information", "troubleshoot", "process_request",
      "escalate", "redirect", "schedule_callback"]),
    required "intent_confidence" unitInterval,
    required "success_likelihood" (category ["very_high", "high", "medium", "low", "very_low"]),
    required "customer_goal" .text, required "implicit_needs" textList, required "blocking_factors" textList,
    required "next_steps" textList,
    required "resolution_complexity" (category ["simple", "moderate", "complex", "very_complex"])]⟩,
  ⟨"customer_support", "response_suggestion", "ResponseSuggestion", .object [
    required "suggested_response" .text, required "tone" (category responseStyles),
    required "priority" (category ["immediate", "high", "medium", "low"]),
    required "response_type" (category ["acknowledgment", "solution", "escalation", "information_request", "closure"]),
    required "key_points" textList, required "follow_up_required" .boolean, required "escalation_suggested" .boolean,
    required "resources_needed" textList, required "estimated_resolution_time" (category ["immediate", "hours", "days", "weeks"]),
    required "alternative_responses" textList, required "personalization_notes" .text]⟩,
  ⟨"customer_support", "urgency_analysis", "UrgencyAnalysis", urgencyShape defaultUrgency⟩,
  ⟨"nlp", "dependency_parsing", "DependencyParsing", .object [
    required "tokens" textList, required "dependencies" (.array dependencyRelation),
    required "root_word" .text, required "syntactic_structure" .text]⟩,
  ⟨"nlp", "keyword_extraction", "KeywordExtraction", .object [
    required "keywords" (.array keyword), required "keyphrases" (.array keyword),
    required "topics" textList, required "summary" .text]⟩,
  ⟨"nlp", "morphological_analysis", "MorphologicalAnalysis", .object [
    required "tokens" textList, required "pos_tags" textList, required "lemmas" textList,
    required "morphological_features" textList]⟩,
  ⟨"nlp", "multilingual_translation", "TranslatedString", .object (translationFields translationCodes)⟩,
  ⟨"nlp", "named_entity_recognition", "NamedEntityRecognition", .object [
    required "persons" (.array entity), required "organizations" (.array entity), required "locations" (.array entity),
    required "dates" (.array entity), required "money" (.array entity), required "percentages" (.array entity),
    required "miscellaneous" (.array entity)]⟩,
  ⟨"nlp", "sentiment_analysis", "SentimentAnalysis", .object [
    required "sentiment" (category ["positive", "negative", "neutral"]), required "confidence" unitInterval,
    required "emotions" (.array (category ["joy", "sadness", "anger", "fear", "surprise", "disgust"])),
    required "emotion_scores" (.array unitInterval), required "polarity" polarityInterval,
    required "subjectivity" unitInterval]⟩,
  ⟨"table", "fillna", "FillNaResponse", .object [
    required "output" (.union [.integer, .real, .text, .boolean, .null])]⟩]

theorem registry_has_unique_task_keys : (taskCatalog.map TaskModel.key).Nodup := by decide

def tasksByDomain (domain : String) : List TaskModel :=
  taskCatalog.filter (fun task => task.domain == domain)

theorem domain_filter_returns_only_its_tasks {task : TaskModel} {domain : String} :
    task ∈ tasksByDomain domain ↔ task ∈ taskCatalog ∧ task.domain = domain := by
  simp [tasksByDomain]

def findTask (key : String) : Option TaskModel :=
  taskCatalog.find? (·.key == key)

theorem registry_lookup_preserves_key {key : String} {task : TaskModel}
    (found : findTask key = some task) : task.key = key := by
  unfold findTask at found
  simpa using List.find?_some (p := fun item : TaskModel => item.key == key) found

open Lean (Json toJson)

private def numberShape (kind : String) (minimum maximum : Option Int) : Json :=
  Json.mkObj [("type", toJson kind), ("minimum", toJson minimum), ("maximum", toJson maximum)]

/-- Structural projection consumed by the Python conformance test. The
projection omits descriptive metadata and keeps ordered, recursively typed
fields, required keys, literal values and numeric bounds. -/
def shapeJson (shape : Shape) : Json :=
  match shape with
  | .null => Json.mkObj [("type", toJson "null")]
  | .text choices => Json.mkObj [("type", toJson "string"), ("choices", toJson choices)]
  | .integer minimum maximum => numberShape "integer" minimum maximum
  | .real minimum maximum => numberShape "number" minimum maximum
  | .boolean expected => Json.mkObj [("type", toJson "boolean"), ("expected", toJson expected)]
  | .array items => Json.mkObj [("type", toJson "array"), ("items", shapeJson items)]
  | .object fields =>
    let encodedFields := fields.attach.map (fun field =>
      Json.mkObj [("name", toJson field.val.1), ("required", toJson field.val.2.1),
        ("shape", shapeJson field.val.2.2)])
    Json.mkObj [("type", toJson "object"), ("additionalProperties", toJson false), ("fields", toJson encodedFields)]
  | .union options =>
    Json.mkObj [("anyOf", toJson (options.attach.map fun option => shapeJson option.val))]
termination_by sizeOf shape
decreasing_by
  all_goals simp_wf
  · have fieldSize := List.sizeOf_lt_of_mem field.property
    obtain ⟨⟨name, required, nested⟩, member⟩ := field
    simp at fieldSize ⊢
    omega
  · have optionSize := List.sizeOf_lt_of_mem option.property
    omega

def taskConformance : Json := Json.mkObj [
  ("enum_limits", toJson [enumMinimum, enumMaximum]),
  ("imputation_limits", toJson [imputationExampleLimit, imputationCharacterBudget, imputationTokenBudget]),
  ("selected_translation", shapeJson (.object (translationFields ["ja", "is", "zh_tw"]))),
  ("configured_urgency", shapeJson (urgencyShape {
    levels := ["緊急", "通常", "簡易"]
    responseTimes := [("緊急", "すぐ"), ("通常", "数日"), ("簡易", "数日")]
    tiers := ["優先"]
  })),
  ("tasks", toJson (taskCatalog.map (fun task =>
    Json.mkObj [("key", toJson task.key), ("domain", toJson task.domain), ("class", toJson task.modelName),
      ("schema", shapeJson task.shape)])))]

end OpenAIVec.SchemaTasks
